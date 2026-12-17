//! Dual translation engine: local `tencent/Hy-MT3-1.8B` (via `llama-server`) and remote OpenAI ChatCompletions.

#![forbid(unsafe_code)]

pub mod context;
pub mod llama_server;
pub mod openai;
pub mod prompt;

use std::collections::BTreeMap;

use manga_core::BubbleKind;
use manga_core::GlossaryEntry;
use manga_core::PageDocument;
use manga_core::TranslationBackend;
use thiserror::Error;

pub use context::TranslationMemory;
pub use llama_server::LlamaServerGuard;
pub use openai::ChatCompletionParams;
pub use openai::build_http_agent;
pub use openai::chat_completions;
pub use openai::chat_completions_with_agent;
pub use prompt::ChatMessage;
pub use prompt::EngineStyle;

/// Maximum bubbles translated in one HY-MT `<source>` XML-tag batch to preserve 100% tag alignment.
const MAX_XML_CHUNK_BUBBLES: usize = 12;

/// Errors produced by local or remote translation engines.
#[derive(Debug, Error)]
#[must_use]
pub enum TranslateError {
    #[error("HTTP request failed: {0}")]
    Http(String),
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Local llama-server error: {0}")]
    Server(String),
    #[error("Missing configuration: {0}")]
    Config(String),
}

struct ResolvedEndpoint<'a> {
    endpoint: String,
    api_key: String,
    model: String,
    params: ChatCompletionParams,
    use_proxy: Option<&'a str>,
    style: EngineStyle,
}

fn resolve_endpoint<'a>(
    backend: &TranslationBackend,
    proxy_url: Option<&'a str>,
) -> Result<ResolvedEndpoint<'a>, TranslateError> {
    match backend {
        TranslationBackend::LocalHyMt3 {
            server_url,
            temperature,
            top_p,
            top_k,
            repetition_penalty,
            ..
        } => Ok(ResolvedEndpoint {
            endpoint: server_url.clone(),
            api_key: String::new(),
            model: "hy-mt3-1.8b".to_string(),
            params: ChatCompletionParams {
                temperature: *temperature,
                top_p: Some(*top_p),
                top_k: Some(*top_k),
                repetition_penalty: Some(*repetition_penalty),
                max_tokens: 1024,
            },
            use_proxy: None,
            style: EngineStyle::LocalHyMt3,
        }),
        TranslationBackend::RemoteOpenAi {
            base_url,
            api_key,
            model,
            temperature,
        } => {
            let is_loopback = base_url.contains("127.0.0.1")
                || base_url.contains("localhost")
                || base_url.contains("[::1]");
            if api_key.trim().is_empty() && !is_loopback {
                return Err(TranslateError::Config(
                    "Remote OpenAI API key is empty".to_string(),
                ));
            }
            Ok(ResolvedEndpoint {
                endpoint: base_url.clone(),
                api_key: api_key.clone(),
                model: model.clone(),
                params: ChatCompletionParams {
                    temperature: *temperature,
                    top_p: None,
                    top_k: None,
                    repetition_penalty: None,
                    max_tokens: 4096,
                },
                use_proxy: if is_loopback { None } else { proxy_url },
                style: EngineStyle::RemoteOpenAi,
            })
        }
    }
}

/// Scans all OCR-completed pages for recurring katakana proper nouns, pre-translates them once
/// to lock canonical Chinese names, and returns a `TranslationMemory` merged with `user_glossary`.
///
/// Any network or parse failure degrades gracefully to `user_glossary` so translation never aborts.
#[must_use]
pub fn build_book_translation_memory(
    pages: &[PageDocument],
    backend: &TranslationBackend,
    user_glossary: &[GlossaryEntry],
    target_language: &str,
    proxy_url: Option<&str>,
) -> TranslationMemory {
    let mut memory = TranslationMemory::new(user_glossary);
    if pages.len() < 2 {
        return memory;
    }

    let candidates = context::extract_katakana_candidates(pages, user_glossary);
    if candidates.is_empty() {
        return memory;
    }

    let Ok(resolved) = resolve_endpoint(backend, proxy_url) else {
        return memory;
    };
    let Ok(agent) = build_http_agent(resolved.use_proxy) else {
        return memory;
    };

    let mut term_params = resolved.params.clone();
    term_params.temperature = term_params.temperature.min(0.1);
    term_params.max_tokens = 512;

    let translated_pairs: Vec<(String, String)> = match resolved.style {
        EngineStyle::LocalHyMt3 => {
            let prompt_text =
                prompt::build_hymt_xml_batch_prompt(&candidates, &[], target_language);
            let msgs = vec![ChatMessage {
                role: "user".to_string(),
                content: prompt_text,
            }];
            match chat_completions_with_agent(
                &agent,
                &resolved.endpoint,
                &resolved.api_key,
                &resolved.model,
                &msgs,
                &term_params,
            ) {
                Ok(raw) => {
                    let parsed = parse_xml_tag_translations(&raw, candidates.len());
                    candidates
                        .iter()
                        .enumerate()
                        .filter_map(|(i, ja)| {
                            parsed.get(&(i + 1)).map(|zh| (ja.clone(), zh.clone()))
                        })
                        .collect()
                }
                Err(_) => Vec::new(),
            }
        }
        EngineStyle::RemoteOpenAi => {
            let indexed: Vec<(String, String)> = candidates
                .iter()
                .enumerate()
                .map(|(i, ja)| ((i + 1).to_string(), ja.clone()))
                .collect();
            let Ok(msgs) = prompt::build_page_messages(
                &indexed,
                &[],
                None,
                target_language,
                EngineStyle::RemoteOpenAi,
            ) else {
                return memory;
            };
            match chat_completions_with_agent(
                &agent,
                &resolved.endpoint,
                &resolved.api_key,
                &resolved.model,
                &msgs,
                &term_params,
            ) {
                Ok(raw) => {
                    let parsed = parse_json_translations(&raw).unwrap_or_default();
                    candidates
                        .iter()
                        .enumerate()
                        .filter_map(|(i, ja)| {
                            parsed
                                .get(&(i + 1).to_string())
                                .map(|zh| (ja.clone(), zh.clone()))
                        })
                        .collect()
                }
                Err(_) => Vec::new(),
            }
        }
    };

    let mut auto_entries = Vec::new();
    for (ja, raw_zh) in translated_pairs {
        let zh = normalize_manga_translation(&raw_zh);
        if is_valid_glossary_translation(&ja, &zh) {
            auto_entries.push(GlossaryEntry {
                source_ja: ja,
                target_zh: zh,
                note: "auto".to_string(),
            });
        }
    }
    memory.extend_auto_glossary(auto_entries);
    memory
}

/// Translates all non-empty bubbles on `page` in reading order using a standalone page call.
pub fn translate_page(
    page: &mut PageDocument,
    backend: &TranslationBackend,
    glossary: &[GlossaryEntry],
    prev_page_context: Option<&str>,
    target_language: &str,
    proxy_url: Option<&str>,
) -> Result<String, TranslateError> {
    let mut memory = TranslationMemory::new(glossary);
    translate_page_inner(
        page,
        backend,
        &mut memory,
        prev_page_context,
        target_language,
        proxy_url,
    )
}

/// Translates all non-empty bubbles on `page` using rolling multi-turn `memory` and book glossary.
pub fn translate_page_with_memory(
    page: &mut PageDocument,
    backend: &TranslationBackend,
    memory: &mut TranslationMemory,
    target_language: &str,
    proxy_url: Option<&str>,
) -> Result<String, TranslateError> {
    translate_page_inner(page, backend, memory, None, target_language, proxy_url)
}

fn translate_page_inner(
    page: &mut PageDocument,
    backend: &TranslationBackend,
    memory: &mut TranslationMemory,
    explicit_prev_context: Option<&str>,
    target_language: &str,
    proxy_url: Option<&str>,
) -> Result<String, TranslateError> {
    let mut ordered_indices: Vec<usize> = (0..page.bubbles.len()).collect();
    ordered_indices.sort_by_key(|&i| page.bubbles[i].reading_order);

    let mut active_bubble_indices: Vec<usize> = Vec::new();
    let mut sanitized_sources: Vec<String> = Vec::new();

    for idx in ordered_indices {
        if page.bubbles[idx].should_preserve_original() {
            page.bubbles[idx].translated_zh.clear();
            continue;
        }
        let cleaned = sanitize_ocr_source(&page.bubbles[idx].source_ja);
        if cleaned.is_empty() {
            page.bubbles[idx].translated_zh.clear();
            continue;
        }
        active_bubble_indices.push(idx);
        sanitized_sources.push(cleaned);
    }

    if active_bubble_indices.is_empty() {
        return Ok(String::new());
    }

    let resolved = resolve_endpoint(backend, proxy_url)?;
    let agent = build_http_agent(resolved.use_proxy)?;

    let translated_all = match resolved.style {
        EngineStyle::LocalHyMt3 => translate_local_hymt3_page(
            &agent,
            &resolved,
            &sanitized_sources,
            memory,
            target_language,
        )?,
        EngineStyle::RemoteOpenAi => {
            let rolling_summary = memory.format_recent_summary();
            let prev_ctx = rolling_summary
                .as_deref()
                .or(explicit_prev_context)
                .filter(|s| !s.trim().is_empty());
            translate_remote_openai_page(
                &agent,
                &resolved,
                &sanitized_sources,
                memory.glossary(),
                prev_ctx,
                target_language,
            )?
        }
    };

    let mut summary_lines = Vec::new();
    let mut speech_ja = Vec::new();
    let mut speech_zh = Vec::new();

    for ((bubble_idx, clean_ja), raw_zh) in active_bubble_indices
        .into_iter()
        .zip(sanitized_sources)
        .zip(translated_all)
    {
        let normalized = normalize_manga_translation(&raw_zh);
        if page.bubbles[bubble_idx].kind == BubbleKind::Speech && !normalized.is_empty() {
            speech_ja.push(clean_ja);
            speech_zh.push(normalized.clone());
            summary_lines.push(normalized.clone());
        }
        page.bubbles[bubble_idx].translated_zh = normalized;
    }

    if !speech_ja.is_empty() {
        memory.record_speech_page(speech_ja, speech_zh);
    }

    Ok(summary_lines.join("\n"))
}

fn translate_local_hymt3_page(
    agent: &ureq::Agent,
    resolved: &ResolvedEndpoint<'_>,
    sanitized_sources: &[String],
    memory: &TranslationMemory,
    target_language: &str,
) -> Result<Vec<String>, TranslateError> {
    let total = sanitized_sources.len();
    let mut final_outputs: Vec<String> = Vec::with_capacity(total);
    let mut intra_page_turns: Vec<ChatMessage> = Vec::new();

    let mut chunk_start = 0usize;
    while chunk_start < total {
        let chunk_end = (chunk_start + MAX_XML_CHUNK_BUBBLES).min(total);
        let chunk_slice = &sanitized_sources[chunk_start..chunk_end];
        let user_prompt =
            prompt::build_hymt_xml_batch_prompt(chunk_slice, memory.glossary(), target_language);

        let mut messages = if chunk_start == 0 {
            memory.build_hymt_history_messages(target_language)
        } else {
            intra_page_turns.clone()
        };
        let had_history = !messages.is_empty();
        messages.push(ChatMessage {
            role: "user".to_string(),
            content: user_prompt.clone(),
        });

        let raw_reply = chat_completions_with_agent(
            agent,
            &resolved.endpoint,
            &resolved.api_key,
            &resolved.model,
            &messages,
            &resolved.params,
        )?;
        let mut parsed = parse_xml_tag_translations(&raw_reply, chunk_slice.len());

        // If multi-turn history caused a tag collapse on this chunk, retry once cleanly without history.
        if had_history && parsed.len() * 2 < chunk_slice.len() {
            let fresh_msgs = vec![ChatMessage {
                role: "user".to_string(),
                content: user_prompt.clone(),
            }];
            if let Ok(retry_reply) = chat_completions_with_agent(
                agent,
                &resolved.endpoint,
                &resolved.api_key,
                &resolved.model,
                &fresh_msgs,
                &resolved.params,
            ) {
                let retry_parsed = parse_xml_tag_translations(&retry_reply, chunk_slice.len());
                if retry_parsed.len() > parsed.len() {
                    parsed = retry_parsed;
                }
            }
        }

        let mut chunk_final = Vec::with_capacity(chunk_slice.len());
        for (offset, src) in chunk_slice.iter().enumerate() {
            let tag_num = offset + 1;
            let candidate = parsed
                .get(&tag_num)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            let translated = match candidate {
                Some(val) if !needs_kana_retry(src, &val) => val,
                _ => {
                    let neighbor_ctx =
                        build_intra_page_neighbor_context(sanitized_sources, chunk_start + offset);
                    translate_single_with_retry(
                        agent,
                        resolved,
                        src,
                        memory.glossary(),
                        neighbor_ctx.as_deref(),
                        target_language,
                    )?
                }
            };
            chunk_final.push(translated);
        }

        let clean_target = prompt::format_hymt_xml_target_reply(&chunk_final);
        intra_page_turns = vec![
            ChatMessage {
                role: "user".to_string(),
                content: user_prompt,
            },
            ChatMessage {
                role: "assistant".to_string(),
                content: clean_target,
            },
        ];

        final_outputs.extend(chunk_final);
        chunk_start = chunk_end;
    }

    Ok(final_outputs)
}

fn translate_remote_openai_page(
    agent: &ureq::Agent,
    resolved: &ResolvedEndpoint<'_>,
    sanitized_sources: &[String],
    glossary: &[GlossaryEntry],
    prev_page_context: Option<&str>,
    target_language: &str,
) -> Result<Vec<String>, TranslateError> {
    let indexed_sources: Vec<(String, String)> = sanitized_sources
        .iter()
        .enumerate()
        .map(|(i, src)| ((i + 1).to_string(), src.clone()))
        .collect();
    let messages = prompt::build_page_messages(
        &indexed_sources,
        glossary,
        prev_page_context,
        target_language,
        EngineStyle::RemoteOpenAi,
    )?;
    let raw_reply = chat_completions_with_agent(
        agent,
        &resolved.endpoint,
        &resolved.api_key,
        &resolved.model,
        &messages,
        &resolved.params,
    )?;
    let parsed = parse_json_translations(&raw_reply).unwrap_or_default();

    let mut outputs = Vec::with_capacity(sanitized_sources.len());
    for (idx, src) in sanitized_sources.iter().enumerate() {
        let key = (idx + 1).to_string();
        let candidate = parsed
            .get(&key)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let translated = match candidate {
            Some(val) if !needs_kana_retry(src, &val) => val,
            _ => {
                let neighbor_ctx = build_intra_page_neighbor_context(sanitized_sources, idx);
                translate_single_with_retry(
                    agent,
                    resolved,
                    src,
                    glossary,
                    neighbor_ctx.as_deref(),
                    target_language,
                )?
            }
        };
        outputs.push(translated);
    }
    Ok(outputs)
}

/// Builds a compact neighboring Japanese context window (`prev 2` + `next 1` bubbles) on the same page.
fn build_intra_page_neighbor_context(all_sources: &[String], index: usize) -> Option<String> {
    let mut lines = Vec::new();
    let prev_start = index.saturating_sub(2);
    for src in &all_sources[prev_start..index] {
        if !src.is_empty() {
            lines.push(src.as_str());
        }
    }
    if let Some(next_src) = all_sources.get(index + 1)
        && !next_src.is_empty()
    {
        lines.push(next_src.as_str());
    }
    if lines.is_empty() {
        None
    } else {
        Some(lines.join("\n"))
    }
}

fn translate_single_with_retry(
    agent: &ureq::Agent,
    resolved: &ResolvedEndpoint<'_>,
    source_text: &str,
    glossary: &[GlossaryEntry],
    context: Option<&str>,
    target_language: &str,
) -> Result<String, TranslateError> {
    let mut single_params = resolved.params.clone();
    if resolved.style == EngineStyle::LocalHyMt3 {
        single_params.max_tokens = 384;
    }

    let msgs = prompt::build_single_messages(
        source_text,
        glossary,
        context,
        target_language,
        resolved.style,
    );
    let first = chat_completions_with_agent(
        agent,
        &resolved.endpoint,
        &resolved.api_key,
        &resolved.model,
        &msgs,
        &single_params,
    )?
    .trim()
    .to_string();
    let echoed_context = context.is_some()
        && (first.chars().count() > source_text.chars().count() * 4 + 12
            || first.lines().count() > source_text.lines().count() * 2 + 1);
    if !needs_kana_retry(source_text, &first) && !echoed_context {
        return Ok(first);
    }

    let retry_msgs =
        prompt::build_single_messages(source_text, glossary, None, target_language, resolved.style);
    single_params.temperature = single_params.temperature.min(0.1);
    let second = chat_completions_with_agent(
        agent,
        &resolved.endpoint,
        &resolved.api_key,
        &resolved.model,
        &retry_msgs,
        &single_params,
    )?
    .trim()
    .to_string();
    if (needs_kana_retry(source_text, &second) && !first.is_empty() && !echoed_context)
        || second.is_empty()
    {
        Ok(first)
    } else {
        Ok(second)
    }
}

/// Pre-cleans OCR text before translation: strips embedded URLs, skips pure-number/non-dialogue
/// remainders, and normalizes stray `<`/`>` so XML tags `<sN>` are never corrupted.
///
/// An ASCII `<` directly adjacent to Japanese kana or kanji is a common OCR misread of `く`.
fn sanitize_ocr_source(raw: &str) -> String {
    let without_urls = manga_core::strip_urls(raw.trim());
    if without_urls.is_empty() || manga_core::is_non_dialogue_text(&without_urls) {
        return String::new();
    }
    let chars: Vec<char> = without_urls.chars().collect();
    let mut out = String::with_capacity(without_urls.len());
    for (i, &ch) in chars.iter().enumerate() {
        match ch {
            '<' => {
                let prev_jp = i > 0 && is_japanese_char(chars[i - 1]);
                let next_jp = i + 1 < chars.len() && is_japanese_char(chars[i + 1]);
                if prev_jp || next_jp {
                    out.push('く');
                } else {
                    out.push('＜');
                }
            }
            '>' => out.push('＞'),
            _ => out.push(ch),
        }
    }
    out.trim().to_string()
}

fn is_japanese_char(c: char) -> bool {
    is_kana(c) || matches!(c, '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}' | '々')
}

/// Parses `<target><s1>...</s1><s2>...</s2></target>` (or bare `<sN>...</sN>`) replies.
fn parse_xml_tag_translations(raw: &str, expected_count: usize) -> BTreeMap<usize, String> {
    let mut map = BTreeMap::new();
    let trimmed = raw.trim();
    let inner = if let Some(start) = trimmed.find("<target>") {
        let after = &trimmed[start + "<target>".len()..];
        if let Some(end) = after.rfind("</target>") {
            &after[..end]
        } else {
            after
        }
    } else {
        trimmed
    };

    for idx in 1..=expected_count {
        let open_tag = format!("<s{idx}>");
        let close_tag = format!("</s{idx}>");
        let Some(open_pos) = inner.find(&open_tag) else {
            continue;
        };
        let value_start = open_pos + open_tag.len();
        let rest = &inner[value_start..];
        let Some(close_rel) = rest.find(&close_tag) else {
            continue;
        };
        let cleaned = strip_residual_xml_tags(&rest[..close_rel]);
        let val = cleaned.trim();
        if !val.is_empty() {
            map.insert(idx, val.to_string());
        }
    }
    map
}

fn strip_residual_xml_tags(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'<'
            && let Some(rel_end) = raw[i..].find('>')
        {
            let tag = &raw[i + 1..i + rel_end];
            if is_known_translation_tag(tag) {
                i += rel_end + 1;
                continue;
            }
        }
        if let Some(ch) = raw[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

fn is_known_translation_tag(tag: &str) -> bool {
    let core = tag.strip_prefix('/').unwrap_or(tag).trim();
    if matches!(core, "target" | "source") {
        return true;
    }
    if let Some(digits) = core.strip_prefix('s') {
        return !digits.is_empty()
            && digits.len() <= 3
            && digits.bytes().all(|b| b.is_ascii_digit());
    }
    false
}

fn is_valid_glossary_translation(ja: &str, zh: &str) -> bool {
    if zh.is_empty() || zh == ja || zh.contains('\n') || zh.contains('<') || zh.contains('>') {
        return false;
    }
    if needs_kana_retry(ja, zh) {
        return false;
    }
    let ja_len = ja.chars().count();
    let zh_len = zh.chars().count();
    zh_len <= ja_len * 3 + 4
}

fn normalize_manga_translation(raw: &str) -> String {
    let stripped = strip_residual_xml_tags(raw);
    let mut cleaned: Vec<String> = stripped
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(normalize_punct_runs)
        .collect();
    if let Some(last) = cleaned.last_mut() {
        *last = last.trim_end_matches(['。', '．']).trim_end().to_string();
    }
    cleaned
        .into_iter()
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Unifies 3-dot/multi-dot ellipses to standard Chinese 6-dot `……` and replaces stray prolonged `ー` runs with `——`.
fn normalize_punct_runs(line: &str) -> String {
    let chars: Vec<char> = line.chars().collect();
    let mut out = String::with_capacity(line.len());
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        if matches!(ch, '…' | '⋯' | '‥') {
            while i < chars.len() && matches!(chars[i], '…' | '⋯' | '‥' | '.') {
                i += 1;
            }
            out.push_str("……");
            continue;
        }
        if ch == '.' {
            let start = i;
            while i < chars.len() && chars[i] == '.' {
                i += 1;
            }
            if i - start >= 2 {
                out.push_str("……");
            } else {
                out.push('.');
            }
            continue;
        }
        if ch == 'ー' {
            let prev_kana = i > 0 && is_kana(chars[i - 1]);
            let mut end = i;
            while end < chars.len() && chars[end] == 'ー' {
                end += 1;
            }
            let next_kana = end < chars.len() && is_kana(chars[end]);
            if !prev_kana && !next_kana {
                out.push_str("——");
            } else {
                for _ in i..end {
                    out.push('ー');
                }
            }
            i = end;
            continue;
        }
        out.push(ch);
        i += 1;
    }
    out
}

fn is_kana(c: char) -> bool {
    ('\u{3040}'..='\u{30FF}').contains(&c)
}

fn needs_kana_retry(source_ja: &str, translated: &str) -> bool {
    let src_kana = source_ja.chars().filter(|&c| is_kana(c)).count();
    if src_kana == 0 {
        return false;
    }
    if translated.trim().is_empty() || translated.trim() == source_ja.trim() {
        return true;
    }
    let out_kana = translated.chars().filter(|&c| is_kana(c)).count();
    out_kana >= 2 && out_kana * 2 >= src_kana
}

fn parse_json_translations(raw: &str) -> Option<BTreeMap<String, String>> {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .unwrap_or(trimmed);
    let stripped = stripped.strip_suffix("```").unwrap_or(stripped).trim();
    if let Ok(map) = serde_json::from_str::<BTreeMap<String, String>>(stripped) {
        return Some(map);
    }
    let start = stripped.find('{')?;
    let end = stripped.rfind('}')?;
    if end <= start {
        return None;
    }
    serde_json::from_str::<BTreeMap<String, String>>(&stripped[start..=end]).ok()
}
