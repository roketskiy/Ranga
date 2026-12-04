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

/// Builds a page-level structured JSON translation prompt in strict reading order (`1..=N`).
pub fn build_page_messages(
    bubbles_ordered: &[(String, String)],
    glossary: &[GlossaryEntry],
    prev_page_context: Option<&str>,
    target_language: &str,
    is_local_hymt3: bool,
) -> Result<Vec<ChatMessage>, TranslateError> {
    let mut json_input = String::from("{\n");
    for (i, (key, text)) in bubbles_ordered.iter().enumerate() {
        let key_json = serde_json::to_string(key)?;
        let val_json = serde_json::to_string(text)?;
        let comma = if i + 1 < bubbles_ordered.len() {
            ","
        } else {
            ""
        };
        json_input.push_str(&format!("  {key_json}: {val_json}{comma}\n"));
    }
    json_input.push('}');
    let mut prompt = String::new();

    if !glossary.is_empty() {
        prompt.push_str("参考下面的翻译：\n");
        for entry in glossary {
            if !entry.source_ja.trim().is_empty() && !entry.target_zh.trim().is_empty() {
                prompt.push_str(&format!(
                    "{} 翻译成 {}\n",
                    entry.source_ja.trim(),
                    entry.target_zh.trim()
                ));
            }
        }
        prompt.push('\n');
    }

    if let Some(bg) = prev_page_context.filter(|s| !s.trim().is_empty()) {
        prompt.push_str("【背景信息】\n上一页译文摘要：\n");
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

    if is_local_hymt3 {
        // Hy-MT3 official guide specifies no default system prompt.
        Ok(vec![ChatMessage {
            role: "user".to_string(),
            content: prompt,
        }])
    } else {
        Ok(vec![
            ChatMessage {
                role: "system".to_string(),
                content: "你是专业的日漫汉化翻译助手，擅长结合漫画上下句语境给出简练自然的中文口语台词（气泡句末不加句号），并严格输出合法 JSON。".to_string(),
            },
            ChatMessage {
                role: "user".to_string(),
                content: prompt,
            },
        ])
    }
}

/// Builds a single-bubble prompt matching Hy-MT3 Default/Terminology templates, with optional brief rolling context.
#[must_use]
pub fn build_single_messages(
    source_text: &str,
    glossary: &[GlossaryEntry],
    context: Option<&str>,
    target_language: &str,
    is_local_hymt3: bool,
) -> Vec<ChatMessage> {
    let mut prompt = String::new();
    if !glossary.is_empty() {
        prompt.push_str("参考下面的翻译：\n");
        for entry in glossary {
            if !entry.source_ja.trim().is_empty() && !entry.target_zh.trim().is_empty() {
                prompt.push_str(&format!(
                    "{} 翻译成 {}\n",
                    entry.source_ja.trim(),
                    entry.target_zh.trim()
                ));
            }
        }
    }
    if let Some(ctx) = context.filter(|s| !s.trim().is_empty()) {
        prompt.push_str("参考上下文：\n");
        prompt.push_str(ctx.trim());
        prompt.push_str("\n\n");
    }
    if is_local_hymt3 {
        prompt.push_str(&format!(
            "将以下日语漫画文本简练翻译为自然口语化的 {target_language}，贴合气泡篇幅且句末不加句号，只输出翻译结果，不要额外解释：\n\n{source_text}"
        ));
    } else {
        prompt.push_str(&format!(
            "将以下日语漫画文本简练翻译为 {target_language}，使用自然口语短句且句末不加句号，注意只需要输出翻译后的结果，不要额外解释：\n\n{source_text}"
        ));
    }

    if is_local_hymt3 {
        vec![ChatMessage {
            role: "user".to_string(),
            content: prompt,
        }]
    } else {
        vec![
            ChatMessage {
                role: "system".to_string(),
                content: "你是专业的日漫汉化翻译助手，只输出简练自然的中文口语台词（句末不加句号），不附带解释。".to_string(),
            },
            ChatMessage {
                role: "user".to_string(),
                content: prompt,
            },
        ]
    }
}
