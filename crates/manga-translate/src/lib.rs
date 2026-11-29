//! Dual translation engine: local `tencent/Hy-MT3-1.8B` (via `llama-server`) and remote OpenAI ChatCompletions.

#![forbid(unsafe_code)]

pub mod llama_server;
pub mod openai;
pub mod prompt;

use std::collections::BTreeMap;

use manga_core::GlossaryEntry;
use manga_core::PageDocument;
use manga_core::TranslationBackend;
use thiserror::Error;

pub use llama_server::LlamaServerGuard;
pub use openai::ChatCompletionParams;
pub use openai::chat_completions;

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

/// Translates all non-empty bubbles on `page` in reading order using either local Hy-MT3-1.8B or remote OpenAI.
pub fn translate_page(
    page: &mut PageDocument,
    backend: &TranslationBackend,
    glossary: &[GlossaryEntry],
    prev_page_context: Option<&str>,
    target_language: &str,
    proxy_url: Option<&str>,
) -> Result<String, TranslateError> {
    let mut indexed_sources: Vec<(String, String)> = Vec::new();
    let mut order_ids: Vec<(usize, String)> = Vec::new();

    let mut ordered_indices: Vec<usize> = (0..page.bubbles.len()).collect();
    ordered_indices.sort_by_key(|&i| page.bubbles[i].reading_order);

    for idx in ordered_indices {
        let src = page.bubbles[idx].source_ja.trim();
        if src.is_empty() {
            continue;
        }
        let key = (indexed_sources.len() + 1).to_string();
        indexed_sources.push((key.clone(), src.to_string()));
        order_ids.push((idx, key));
    }

    if order_ids.is_empty() {
        return Ok(String::new());
    }

    let (endpoint, api_key, model, params, use_proxy) = match backend {
        TranslationBackend::LocalHyMt3 {
            server_url,
            temperature,
            top_p,
            top_k,
            repetition_penalty,
            ..
        } => (
            server_url.clone(),
            String::new(),
            "hy-mt3-1.8b".to_string(),
            ChatCompletionParams {
                temperature: *temperature,
                top_p: Some(*top_p),
                top_k: Some(*top_k),
                repetition_penalty: Some(*repetition_penalty),
                max_tokens: 4096,
            },
            None,
        ),
        TranslationBackend::RemoteOpenAi {
            base_url,
            api_key,
            model,
            temperature,
        } => {
            let is_loopback =
                base_url.contains("127.0.0.1") || base_url.contains("localhost") || base_url.contains("[::1]");
            if api_key.trim().is_empty() && !is_loopback {
                return Err(TranslateError::Config("Remote OpenAI API key is empty".to_string()));
            }
            (
                base_url.clone(),
                api_key.clone(),
                model.clone(),
                ChatCompletionParams {
                    temperature: *temperature,
                    top_p: None,
                    top_k: None,
                    repetition_penalty: None,
                    max_tokens: 4096,
                },
                if is_loopback { None } else { proxy_url },
            )
        }
    };

    let is_local_hymt3 = matches!(backend, TranslationBackend::LocalHyMt3 { .. });
    let mut summary_lines = Vec::new();

    if is_local_hymt3 {
        let mut ctx_lines: Vec<String> = prev_page_context
            .unwrap_or_default()
            .lines()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .collect();
        if ctx_lines.len() > 4 {
            ctx_lines = ctx_lines.split_off(ctx_lines.len() - 4);
        }

        for (bubble_idx, _) in order_ids {
            let single_src = page.bubbles[bubble_idx].source_ja.trim().to_string();
            let rolling_ctx = if ctx_lines.is_empty() {
                None
            } else {
                Some(ctx_lines.join("\n"))
            };
            let translated = translate_single_with_retry(
                &endpoint,
                &api_key,
                &model,
                &single_src,
                glossary,
                rolling_ctx.as_deref(),
                target_language,
                true,
                &params,
                use_proxy,
            )?;
            if !translated.is_empty() {
                ctx_lines.push(translated.clone());
                if ctx_lines.len() > 4 {
                    ctx_lines.remove(0);
                }
            }
            summary_lines.push(translated.clone());
            page.bubbles[bubble_idx].translated_zh = translated;
        }
    } else {
        let messages = prompt::build_page_messages(
            &indexed_sources,
            glossary,
            prev_page_context,
            target_language,
            false,
        )?;
        let raw_reply = chat_completions(&endpoint, &api_key, &model, &messages, &params, use_proxy)?;
        let parsed = parse_json_translations(&raw_reply).unwrap_or_default();

        for (bubble_idx, key) in order_ids {
            let single_src = page.bubbles[bubble_idx].source_ja.trim().to_string();
            let candidate = parsed
                .get(&key)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            let translated = match candidate {
                Some(val) if !needs_kana_retry(&single_src, &val) => val,
                _ => translate_single_with_retry(
                    &endpoint,
                    &api_key,
                    &model,
                    &single_src,
                    glossary,
                    None,
                    target_language,
                    false,
                    &params,
                    use_proxy,
                )?,
            };
            summary_lines.push(translated.clone());
            page.bubbles[bubble_idx].translated_zh = translated;
        }
    }

    Ok(summary_lines.join("\n"))
}

#[allow(clippy::too_many_arguments)]
fn translate_single_with_retry(
    endpoint: &str,
    api_key: &str,
    model: &str,
    source_text: &str,
    glossary: &[GlossaryEntry],
    context: Option<&str>,
    target_language: &str,
    is_local_hymt3: bool,
    params: &ChatCompletionParams,
    proxy_url: Option<&str>,
) -> Result<String, TranslateError> {
    let msgs = prompt::build_single_messages(source_text, glossary, context, target_language, is_local_hymt3);
    let first = chat_completions(endpoint, api_key, model, &msgs, params, proxy_url)?
        .trim()
        .to_string();
    if !needs_kana_retry(source_text, &first) {
        return Ok(first);
    }

    let retry_msgs = prompt::build_single_messages(source_text, glossary, None, target_language, is_local_hymt3);
    let mut retry_params = params.clone();
    retry_params.temperature = retry_params.temperature.min(0.2);
    let second = chat_completions(endpoint, api_key, model, &retry_msgs, &retry_params, proxy_url)?
        .trim()
        .to_string();
    if needs_kana_retry(source_text, &second) && !first.is_empty() {
        Ok(first)
    } else {
        Ok(second)
    }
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
