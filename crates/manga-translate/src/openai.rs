//! OpenAI ChatCompletions (`/v1/chat/completions`) client shared by local and remote backends.

use std::sync::OnceLock;
use std::time::Duration;

use serde::Deserialize;
use serde::Serialize;

use crate::TranslateError;
use crate::prompt::ChatMessage;

static DIRECT_AGENT: OnceLock<ureq::Agent> = OnceLock::new();

/// Sampling parameters for `/v1/chat/completions`.
#[derive(Clone, Debug)]
pub struct ChatCompletionParams {
    pub temperature: f32,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub repetition_penalty: Option<f32>,
    pub max_tokens: u32,
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: &'a [ChatMessage],
    temperature: f32,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_k: Option<u32>,
    #[serde(rename = "repeat_penalty", skip_serializing_if = "Option::is_none")]
    repetition_penalty: Option<f32>,
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatChoiceMessage,
}

#[derive(Deserialize)]
struct ChatChoiceMessage {
    content: Option<String>,
}

/// Builds a reusable HTTP agent with optional proxy settings for Keep-Alive pooling.
pub fn build_http_agent(proxy_url: Option<&str>) -> Result<ureq::Agent, TranslateError> {
    let mut builder = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(120)));
    if let Some(proxy_str) = proxy_url.filter(|s| !s.trim().is_empty()) {
        let proxy = ureq::Proxy::new(proxy_str)
            .map_err(|err| TranslateError::Http(format!("Invalid proxy {proxy_str}: {err}")))?;
        builder = builder.proxy(Some(proxy));
    }
    Ok(builder.build().into())
}

/// Calls an OpenAI-compatible `/chat/completions` endpoint using a shared or direct HTTP agent.
pub fn chat_completions(
    base_url: &str,
    api_key: &str,
    model: &str,
    messages: &[ChatMessage],
    params: &ChatCompletionParams,
    proxy_url: Option<&str>,
) -> Result<String, TranslateError> {
    if proxy_url.is_none_or(|s| s.trim().is_empty()) {
        let agent = DIRECT_AGENT.get_or_init(|| {
            ureq::Agent::config_builder()
                .timeout_global(Some(Duration::from_secs(120)))
                .build()
                .into()
        });
        return chat_completions_with_agent(agent, base_url, api_key, model, messages, params);
    }
    let agent = build_http_agent(proxy_url)?;
    chat_completions_with_agent(&agent, base_url, api_key, model, messages, params)
}

/// Calls an OpenAI-compatible `/chat/completions` endpoint reusing `agent` for HTTP Keep-Alive.
pub fn chat_completions_with_agent(
    agent: &ureq::Agent,
    base_url: &str,
    api_key: &str,
    model: &str,
    messages: &[ChatMessage],
    params: &ChatCompletionParams,
) -> Result<String, TranslateError> {
    let trimmed = base_url.trim_end_matches('/');
    let url = if trimmed.ends_with("/chat/completions") {
        trimmed.to_string()
    } else {
        format!("{trimmed}/chat/completions")
    };

    let payload = ChatRequest {
        model,
        messages,
        temperature: params.temperature,
        max_tokens: params.max_tokens,
        top_p: params.top_p,
        top_k: params.top_k,
        repetition_penalty: params.repetition_penalty,
    };

    let mut req = agent.post(&url).header("Content-Type", "application/json");
    if !api_key.trim().is_empty() {
        req = req.header("Authorization", &format!("Bearer {}", api_key.trim()));
    }

    let mut resp = req
        .send_json(&payload)
        .map_err(|err| TranslateError::Http(format!("POST {url}: {err}")))?;
    let parsed: ChatResponse = resp
        .body_mut()
        .read_json()
        .map_err(|err| TranslateError::Http(format!("Decode response from {url}: {err}")))?;

    parsed
        .choices
        .into_iter()
        .next()
        .and_then(|c| c.message.content)
        .ok_or_else(|| TranslateError::Http(format!("Empty choices from {url}")))
}
