//! Prompt builders matching `tencent/Hy-MT3-1.8B` official templates and OpenAI ChatCompletions.

use manga_core::GlossaryEntry;
use serde::Serialize;

use crate::TranslateError;

/// One chat message sent to OpenAI `/v1/chat/completions`.
#[derive(Clone, Debug, Serialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// Prompt formatting style for local `Hy-MT3-1.8B` versus remote chat LLMs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineStyle {
    /// Uses official HY-MT SFT templates (`<source>` tags, terminology, and context) with no system prompt.
    LocalHyMt3,
    /// Uses structured JSON instructions and a manga localization system prompt for general chat LLMs.
    RemoteOpenAi,
}

/// Filters `glossary` down to non-empty entries whose Japanese term appears in `haystack`.
#[must_use]
pub fn filter_relevant_glossary<'a>(
    glossary: &'a [GlossaryEntry],
    haystack: &str,
) -> Vec<&'a GlossaryEntry> {
    let mut matched = Vec::new();
    for entry in glossary {
        let ja = entry.source_ja.trim();
        let zh = entry.target_zh.trim();
        if !ja.is_empty() && !zh.is_empty() && haystack.contains(ja) {
            matched.push(entry);
        }
    }
    matched
}

/// Formats matched glossary entries using the official HY-MT terminology intervention header.
#[must_use]
pub fn format_glossary_block(entries: &[&GlossaryEntry]) -> String {
    if entries.is_empty() {
        return String::new();
    }
    let mut out = String::from("参考下面的翻译：\n");
    for entry in entries {
        let ja = entry.source_ja.trim();
        let zh = entry.target_zh.trim();
        if !ja.is_empty() && !zh.is_empty() {
            out.push_str(&format!("{ja} 翻译成 {zh}\n"));
        }
    }
    out
}

/// Builds the official HY-MT `<source>` XML-tag formatted translation prompt for an ordered slice of bubbles.
///
/// Each bubble is wrapped in `<s1>...</s1>` .. `<sN>...</sN>` so `Hy-MT3-1.8B` translates the full page
/// with bidirectional intra-page context while preserving exact bubble boundaries.
#[must_use]
pub fn build_hymt_xml_batch_prompt(
    bubbles_ordered: &[String],
    glossary: &[GlossaryEntry],
    target_language: &str,
) -> String {
    let joined = bubbles_ordered.join("\n");
    let matched = filter_relevant_glossary(glossary, &joined);
    let glossary_block = format_glossary_block(&matched);

    let mut tagged = String::new();
    for (idx, text) in bubbles_ordered.iter().enumerate() {
        let num = idx + 1;
        tagged.push_str(&format!("<s{num}>{text}</s{num}>"));
    }

    format!(
        "{glossary_block}将以下<source></source>之间的文本翻译为{target_language}，注意只需要输出翻译后的结果，不要额外解释，原文中的标签表示标签内文本包含格式信息，需要在译文中相应的位置尽量保留该标签。输出格式为：<target>str</target>\n\n<source>{tagged}</source>"
    )
}

/// Formats an assistant `<target><s1>...</s1></target>` turn for multi-turn rolling history.
#[must_use]
pub fn format_hymt_xml_target_reply(translations_ordered: &[String]) -> String {
    let mut tagged = String::from("<target>");
    for (idx, text) in translations_ordered.iter().enumerate() {
        let num = idx + 1;
        tagged.push_str(&format!("<s{num}>{text}</s{num}>"));
    }
    tagged.push_str("</target>");
    tagged
}

/// Builds a page-level structured JSON translation prompt in strict reading order (`1..=N`).
pub fn build_page_messages(
    bubbles_ordered: &[(String, String)],
    glossary: &[GlossaryEntry],
    prev_page_context: Option<&str>,
    target_language: &str,
    style: EngineStyle,
) -> Result<Vec<ChatMessage>, TranslateError> {
    let mut json_input = String::from("{\n");
    let mut haystack = String::new();
    for (i, (key, text)) in bubbles_ordered.iter().enumerate() {
        let key_json = serde_json::to_string(key)?;
        let val_json = serde_json::to_string(text)?;
        let comma = if i + 1 < bubbles_ordered.len() {
            ","
        } else {
            ""
        };
        json_input.push_str(&format!("  {key_json}: {val_json}{comma}\n"));
        haystack.push_str(text);
        haystack.push('\n');
    }
    json_input.push('}');

    let mut prompt = String::new();
    let matched = filter_relevant_glossary(glossary, &haystack);
    if !matched.is_empty() {
        prompt.push_str(&format_glossary_block(&matched));
        prompt.push('\n');
    }

    if let Some(bg) = prev_page_context.filter(|s| !s.trim().is_empty()) {
        prompt.push_str("【背景信息】\n前文台词：\n");
        prompt.push_str(bg.trim());
        prompt.push_str("\n\n");
    }

    prompt.push_str(&format!(
        "# 任务目标\n将下方 json_input 中的 JSON 格式漫画台词翻译为简练自然的 {target_language}。\n\n\
         # 严格约束\n\
         1. 结构锁定：绝对保持原有的 JSON 键名（\"1\"、\"2\" 等）和数据结构不变，仅输出合法 JSON，不要额外解释。\n\
         2. 漫画口语精简：仅翻译 JSON 中的日文台词字符串值，结合语境译为贴合气泡篇幅的自然口语短句，避免冗余主语和书面长句，容错修正明显 OCR 错别字；省略号统一使用六点“……”，气泡句末通常不加句号（保留 ！、？、…… 等语气标点）。\n\
         3. 禁止修改：严禁修改或翻译任何 JSON 键名。\n\n\
         # 数据输入\n{json_input}"
    ));

    match style {
        EngineStyle::LocalHyMt3 => Ok(vec![ChatMessage {
            role: "user".to_string(),
            content: prompt,
        }]),
        EngineStyle::RemoteOpenAi => Ok(vec![
            ChatMessage {
                role: "system".to_string(),
                content: "你是专业的日漫汉化翻译助手，擅长结合漫画上下句语境给出简练自然的中文口语台词（气泡句末不加句号），并严格输出合法 JSON。".to_string(),
            },
            ChatMessage {
                role: "user".to_string(),
                content: prompt,
            },
        ]),
    }
}

/// Builds a single-bubble prompt matching official HY-MT standard/contextual/terminology templates.
#[must_use]
pub fn build_single_messages(
    source_text: &str,
    glossary: &[GlossaryEntry],
    context: Option<&str>,
    target_language: &str,
    style: EngineStyle,
) -> Vec<ChatMessage> {
    let matched = filter_relevant_glossary(glossary, source_text);
    let glossary_block = format_glossary_block(&matched);
    let clean_ctx = context.map(str::trim).filter(|s| !s.is_empty());

    match style {
        EngineStyle::LocalHyMt3 => {
            let content = match clean_ctx {
                Some(ctx) => format!(
                    "{glossary_block}{ctx}\n参考上面的信息，把下面的文本翻译成{target_language}，注意不需要翻译上文，也不要额外解释：\n\n{source_text}"
                ),
                None => format!(
                    "{glossary_block}将以下文本翻译为{target_language}，注意只需要输出翻译后的结果，不要额外解释：\n\n{source_text}"
                ),
            };
            vec![ChatMessage {
                role: "user".to_string(),
                content,
            }]
        }
        EngineStyle::RemoteOpenAi => {
            let mut content = glossary_block;
            if let Some(ctx) = clean_ctx {
                content.push_str("参考上下文：\n");
                content.push_str(ctx);
                content.push_str("\n\n");
            }
            content.push_str(&format!(
                "将以下日语漫画文本简练翻译为 {target_language}，使用自然口语短句且句末不加句号，注意只需要输出翻译后的结果，不要额外解释：\n\n{source_text}"
            ));
            vec![
                ChatMessage {
                    role: "system".to_string(),
                    content: "你是专业的日漫汉化翻译助手，只输出简练自然的中文口语台词（句末不加句号），不附带解释。".to_string(),
                },
                ChatMessage {
                    role: "user".to_string(),
                    content,
                },
            ]
        }
    }
}
