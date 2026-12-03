//! Folds a released chat completion stream into one `chat.completion`.

use goodfire_monitor::chat::{tool_calls, ChatChunk};
use openai_protocol::chat::ChatCompletionResponse;
use serde_json::{json, Value};

pub(super) fn fold_chunks(chunks: &[ChatChunk]) -> Result<ChatCompletionResponse, String> {
    let first = chunks.first().ok_or("cannot fold zero chunks")?;
    let mut role = json!("assistant");
    let (mut content, mut reasoning) = (None::<String>, None::<String>);
    let (mut finish, mut matched_stop) = (None, None);
    let mut usage = None;
    let mut logprobs = Vec::new();
    for chunk in chunks {
        if chunk.usage.is_some() {
            usage.clone_from(&chunk.usage);
        }
        if chunk.choices.len() > 1 {
            return Err("multiple choices are unsupported".into());
        }
        for choice in &chunk.choices {
            if choice.index != 0 {
                return Err("expected choice index 0".into());
            }
            let delta = &choice.delta;
            if let Some(given) = delta.other.get("role").filter(|r| !r.is_null()) {
                role.clone_from(given);
            }
            // Match OpenAiChat::reasoning: `reasoning_content` wins over `reasoning`.
            let delta_reasoning = delta
                .reasoning_content
                .as_deref()
                .or_else(|| delta.other.get("reasoning").and_then(Value::as_str));
            for (merged, fragment) in [
                (&mut content, delta.content.as_deref()),
                (&mut reasoning, delta_reasoning),
            ] {
                if let Some(fragment) = fragment {
                    merged.get_or_insert_with(String::new).push_str(fragment);
                }
            }
            if let Some(reason) = &choice.finish_reason {
                if finish.is_some() {
                    return Err("duplicate finish reason".into());
                }
                finish = Some(reason.clone());
                matched_stop = choice.other.get("matched_stop").cloned();
            }
            let tokens = choice.other.get("logprobs").and_then(|l| l.get("content"));
            logprobs.extend(
                tokens
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .cloned(),
            );
        }
    }
    let finish = finish.ok_or("cannot fold response without a finished choice")?;
    let mut message = json!({"role": role, "content": content, "reasoning_content": reasoning});
    let mut calls = tool_calls(chunks).map_err(|e| e.to_string())?;
    for call in &mut calls {
        if call["type"].is_null() {
            call["type"] = json!("function");
        }
    }
    if !calls.is_empty() {
        message["tool_calls"] = Value::Array(calls);
    }
    let completion = json!({
        "id": first.other.get("id"),
        "object": "chat.completion",
        "created": first.other.get("created"),
        "model": first.other.get("model"),
        "choices": [{
            "index": 0,
            "message": message,
            "logprobs": (!logprobs.is_empty()).then(|| json!({"content": logprobs})),
            "finish_reason": finish,
            "matched_stop": matched_stop,
        }],
        "usage": usage,
        "system_fingerprint": first.other.get("system_fingerprint"),
    });
    serde_json::from_value(completion).map_err(|e| format!("cannot fold the released chunks: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(value: Value) -> ChatChunk {
        ChatChunk::try_from(value).unwrap()
    }

    #[test]
    fn folds_reasoning_alias_and_prefers_reasoning_content() {
        let chunks = vec![
            chunk(json!({
                "id": "chat-1", "object": "chat.completion.chunk", "created": 1, "model": "mock",
                "choices": [{"index": 0, "delta": {"reasoning": "step 1 ", "monitoring": {}}, "finish_reason": null}]
            })),
            chunk(json!({
                "id": "chat-1", "object": "chat.completion.chunk", "created": 1, "model": "mock",
                "choices": [{"index": 0, "delta": {"reasoning_content": "step 2", "reasoning": "dup", "monitoring": {}}, "finish_reason": null}]
            })),
            chunk(json!({
                "id": "chat-1", "object": "chat.completion.chunk", "created": 1, "model": "mock",
                "choices": [{"index": 0, "delta": {"content": "answer", "monitoring": {}}, "finish_reason": null}]
            })),
            chunk(json!({
                "id": "chat-1", "object": "chat.completion.chunk", "created": 1, "model": "mock",
                "choices": [{"index": 0, "delta": {"monitoring": {}}, "finish_reason": "stop"}]
            })),
        ];

        let completion = fold_chunks(&chunks).unwrap();
        let value = serde_json::to_value(&completion).unwrap();
        assert_eq!(
            value["choices"][0]["message"]["reasoning_content"],
            json!("step 1 step 2")
        );
        assert_eq!(value["choices"][0]["message"]["content"], json!("answer"));
        assert_eq!(value["choices"][0]["finish_reason"], json!("stop"));
    }

    #[test]
    fn preserves_usage_attached_to_finish_chunk_with_choices() {
        let chunks = vec![
            chunk(json!({
                "id": "chat-1", "object": "chat.completion.chunk", "created": 1, "model": "mock",
                "choices": [{"index": 0, "delta": {"content": "hi", "monitoring": {}}, "finish_reason": null}]
            })),
            chunk(json!({
                "id": "chat-1", "object": "chat.completion.chunk", "created": 1, "model": "mock",
                "choices": [{"index": 0, "delta": {"monitoring": {}}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}
            })),
        ];

        let completion = fold_chunks(&chunks).unwrap();
        let value = serde_json::to_value(&completion).unwrap();
        assert_eq!(value["choices"][0]["message"]["content"], json!("hi"));
        assert_eq!(value["usage"]["prompt_tokens"], json!(2));
        assert_eq!(value["usage"]["completion_tokens"], json!(3));
        assert_eq!(value["usage"]["total_tokens"], json!(5));
    }
}
