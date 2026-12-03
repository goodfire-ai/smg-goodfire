//! Probe monitoring helpers for HTTP disaggregated prefill/decode (`PDRouter`).
//!
//! Keeps prompt-score extraction/merging and `goodfire_probe` client-leak
//! stripping self-contained so `pd_router.rs` only carries minimal call-site
//! hooks.

use bytes::Bytes;
use memchr::memmem;
use serde_json::{json, Map, Value};

use crate::routers::common::{
    kv_transfer::{strip_goodfire_probe_from_value, GOODFIRE_PROBE_KEY},
    sse::SseEncoder,
};

/// Normalized prompt probe scores: `{probe: {"first_position": 0, "values": [...]}}`.
pub(super) type ProbeScoresMap = Map<String, Value>;

/// Whether the request asked for per-token probe scores (`return_probe_scores: true`).
pub(super) fn request_returns_probe_scores(other: &Map<String, Value>) -> bool {
    other
        .get("return_probe_scores")
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

/// Whether the request carries probe monitoring parameters
/// (`requested_monitors` or `return_probe_scores: true`).
pub(super) fn request_has_monitoring(other: &Map<String, Value>) -> bool {
    request_returns_probe_scores(other)
        || other
            .get("requested_monitors")
            .is_some_and(|v| !v.is_null())
}

/// Whether `bytes` ends with a complete SSE frame delimiter.
pub(super) fn ends_with_frame_delimiter(bytes: &[u8]) -> bool {
    bytes.ends_with(b"\n\n") || bytes.ends_with(b"\r\n\r\n") || bytes.ends_with(b"\r\r")
}

/// Normalize a `monitoring.scores` map from a prefill response object into
/// `{probe: {"first_position": 0, "values": [...]}}` covering prompt tokens `0..P-1`.
fn extract_prompt_scores_from_monitoring(monitoring: &Value) -> Option<ProbeScoresMap> {
    let scores = monitoring.get("scores")?.as_object()?;
    let prompt_cap = monitoring
        .get("prompt_token_count")
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok());
    let mut out = Map::new();
    for (probe, entry) in scores {
        let Some(obj) = entry.as_object() else {
            continue;
        };
        if obj
            .get("first_position")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            != 0
        {
            continue;
        }
        let Some(values) = obj.get("values").and_then(Value::as_array) else {
            continue;
        };
        let end = prompt_cap.map_or(values.len(), |cap| values.len().min(cap));
        if end == 0 {
            continue;
        }
        out.insert(
            probe.clone(),
            json!({"first_position": 0, "values": &values[..end]}),
        );
    }
    (!out.is_empty()).then_some(out)
}

/// Extract prompt probe `scores` from one parsed prefill JSON payload:
/// - OpenAI non-streaming (`choices[0].message.monitoring.scores`, vLLM PD & SGLang PD)
/// - OpenAI streaming (`choices[0].delta.monitoring.scores`, SGLang PD SSE)
/// - SGLang native `/generate` (`meta_info.prompt_probe_scores`)
fn extract_probe_scores_from_value(value: &Value) -> Option<ProbeScoresMap> {
    for ptr in [
        "/choices/0/message/monitoring",
        "/choices/0/delta/monitoring",
    ] {
        if let Some(scores) = value
            .pointer(ptr)
            .and_then(extract_prompt_scores_from_monitoring)
        {
            return Some(scores);
        }
    }
    let raw_prompt = value
        .pointer("/meta_info/prompt_probe_scores")?
        .as_object()?;
    let mut out = Map::new();
    for (probe, entry) in raw_prompt {
        let values = match entry {
            Value::Array(arr) => arr,
            Value::Object(obj) => match obj.get("values").and_then(Value::as_array) {
                Some(arr) => arr,
                None => continue,
            },
            _ => continue,
        };
        if !values.is_empty() {
            out.insert(
                probe.clone(),
                json!({"first_position": 0, "values": values}),
            );
        }
    }
    (!out.is_empty()).then_some(out)
}

/// Extract prompt probe `scores` from a prefill HTTP response body, whether it
/// arrived as JSON (vLLM PD / non-streaming SGLang PD) or SSE (streaming SGLang PD).
pub(super) fn extract_prefill_probe_scores(prefill_bytes: &[u8]) -> Option<ProbeScoresMap> {
    if let Ok(value) = serde_json::from_slice::<Value>(prefill_bytes) {
        return extract_probe_scores_from_value(&value);
    }
    let text = std::str::from_utf8(prefill_bytes).ok()?;
    for line in text.lines() {
        let Some(data) = line.strip_prefix("data:").map(str::trim) else {
            continue;
        };
        if data.is_empty() || data == "[DONE]" {
            continue;
        }
        if let Ok(value) = serde_json::from_str::<Value>(data) {
            if let Some(scores) = extract_probe_scores_from_value(&value) {
                return Some(scores);
            }
        }
    }
    None
}

/// Merge prefill prompt `scores` (`first_position: 0`, `0..P-1`) into a decode
/// `monitoring.scores` object, contiguously prepending prompt values before any
/// decode output values (`P..P+k`) on the same probe.
fn merge_probe_scores_map(
    target_scores: &mut Map<String, Value>,
    prefill_scores: &ProbeScoresMap,
) -> bool {
    let mut merged_any = false;
    for (probe, prefill_entry) in prefill_scores {
        let Some(prefill_vals) = prefill_entry.get("values").and_then(Value::as_array) else {
            continue;
        };
        match target_scores.get_mut(probe).and_then(Value::as_object_mut) {
            Some(decode_entry) => {
                let decode_first_pos = decode_entry
                    .get("first_position")
                    .and_then(Value::as_u64)
                    .and_then(|n| usize::try_from(n).ok());
                if decode_first_pos == Some(0) {
                    continue;
                }
                if decode_entry.get("values").is_some_and(Value::is_array) {
                    if let Some(Value::Array(decode_vec)) =
                        decode_entry.get_mut("values").map(std::mem::take)
                    {
                        // Trim any overlapping prefill dummy token if prefill omitted
                        // `prompt_token_count` so decode values stay aligned at `first_position`.
                        let prefill_len = decode_first_pos
                            .map_or(prefill_vals.len(), |fp| prefill_vals.len().min(fp));
                        let mut combined = Vec::with_capacity(prefill_len + decode_vec.len());
                        combined.extend(prefill_vals[..prefill_len].iter().cloned());
                        combined.extend(decode_vec);
                        decode_entry.insert("first_position".to_owned(), Value::from(0));
                        decode_entry.insert("values".to_owned(), Value::Array(combined));
                        merged_any = true;
                    }
                } else {
                    target_scores.insert(probe.clone(), prefill_entry.clone());
                    merged_any = true;
                }
            }
            None => {
                target_scores.insert(probe.clone(), prefill_entry.clone());
                merged_any = true;
            }
        }
    }
    merged_any
}

/// Merge prefill prompt `scores` into `choices[0].<field>.monitoring.scores`
/// (`"message"` or `"delta"`) or `meta_info.prompt_probe_scores` (`/generate`).
/// Returns `(modified, visited_target)`.
fn merge_probe_scores_in_choice_field(
    decode_json: &mut Value,
    field: &str,
    prefill_scores: &ProbeScoresMap,
) -> (bool, bool) {
    if prefill_scores.is_empty() {
        return (false, true);
    }
    if let Some(target_obj) = decode_json
        .pointer_mut(&format!("/choices/0/{field}"))
        .and_then(Value::as_object_mut)
    {
        let Some(scores_obj) = target_obj
            .entry("monitoring")
            .or_insert_with(|| Value::Object(Map::new()))
            .as_object_mut()
            .and_then(|m| {
                m.entry("scores")
                    .or_insert_with(|| Value::Object(Map::new()))
                    .as_object_mut()
            })
        else {
            return (false, true);
        };
        return (merge_probe_scores_map(scores_obj, prefill_scores), true);
    }
    if let Some(meta) = decode_json
        .get_mut("meta_info")
        .and_then(Value::as_object_mut)
    {
        let already_present = meta
            .get("prompt_probe_scores")
            .and_then(Value::as_object)
            .is_some_and(|m| !m.is_empty());
        if !already_present {
            let prompt_map: Map<String, Value> = prefill_scores
                .iter()
                .filter_map(|(k, v)| v.get("values").map(|vals| (k.clone(), vals.clone())))
                .collect();
            if !prompt_map.is_empty() {
                meta.insert("prompt_probe_scores".to_owned(), Value::Object(prompt_map));
                return (true, true);
            }
        }
        return (false, true);
    }
    (false, false)
}

/// Merge prefill prompt `scores` into a non-streaming decode JSON response.
pub(super) fn merge_probe_scores_non_streaming(
    prefill_scores: &ProbeScoresMap,
    decode_json: &mut Value,
) -> bool {
    merge_probe_scores_in_choice_field(decode_json, "message", prefill_scores).0
}

/// Merge prefill prompt `scores` into streaming chunk 0 (`choices[0].delta` or
/// `meta_info`), consuming `prefill_scores` once the first choice/meta frame is
/// visited so prompt scores are never duplicated onto later chunks.
pub(super) fn merge_probe_scores_streaming_chunk(
    prefill_scores: &mut Option<ProbeScoresMap>,
    decode_json: &mut Value,
) -> bool {
    let Some(scores) = prefill_scores.as_ref() else {
        return false;
    };
    let (modified, visited_target) =
        merge_probe_scores_in_choice_field(decode_json, "delta", scores);
    if visited_target {
        *prefill_scores = None;
    }
    modified
}

/// Strip `kv_transfer_params.goodfire_probe` from a raw JSON response body
/// (zero-cost fast path when absent). Returns `(bytes, modified)` so callers
/// drop any stale upstream `Content-Length` header when modified.
pub(super) fn strip_goodfire_probe_from_bytes(body: Bytes) -> (Bytes, bool) {
    if memmem::find(&body, GOODFIRE_PROBE_KEY.as_bytes()).is_none() {
        return (body, false);
    }
    let Ok(mut value) = serde_json::from_slice::<Value>(&body) else {
        return (body, false);
    };
    if !strip_goodfire_probe_from_value(&mut value) {
        return (body, false);
    }
    match serde_json::to_vec(&value) {
        Ok(stripped) => (Bytes::from(stripped), true),
        Err(_) => (body, false),
    }
}

/// Strip `kv_transfer_params.goodfire_probe` from one SSE frame (single-line
/// `data:` or multi-line `event:`/`data:`). Returns `Some` only when modified.
pub(super) fn strip_goodfire_probe_from_sse_frame(
    frame: &[u8],
    encoder: &mut SseEncoder,
) -> Option<Bytes> {
    if memmem::find(frame, GOODFIRE_PROBE_KEY.as_bytes()).is_none() {
        return None;
    }
    let frame_str = std::str::from_utf8(frame).ok()?;
    if let Some(trimmed) = frame_str.strip_prefix("data:").map(str::trim) {
        if !trimmed.contains(['\n', '\r']) {
            let mut value: Value = serde_json::from_str(trimmed).ok()?;
            return strip_goodfire_probe_from_value(&mut value)
                .then(|| encoder.encode_data(&value).ok())
                .flatten();
        }
    }
    let mut modified = false;
    let mut out = String::with_capacity(frame_str.len());
    for segment in frame_str.split_inclusive('\n') {
        let (line, eol) = segment
            .strip_suffix("\r\n")
            .map(|l| (l, "\r\n"))
            .or_else(|| segment.strip_suffix('\n').map(|l| (l, "\n")))
            .unwrap_or((segment, ""));
        if let Some(rest) = line.strip_prefix("data:") {
            if let Ok(mut value) = serde_json::from_str::<Value>(rest.trim()) {
                if strip_goodfire_probe_from_value(&mut value) {
                    if let Ok(serialized) = serde_json::to_string(&value) {
                        out.push_str("data: ");
                        out.push_str(&serialized);
                        out.push_str(eol);
                        modified = true;
                        continue;
                    }
                }
            }
        }
        out.push_str(segment);
    }
    modified.then(|| Bytes::from(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_trims_prefill_dummy_token_and_handles_sse_and_generate() {
        let vllm = json!({"choices":[{"index":0,"message":{"monitoring":{
            "prompt_token_count":3,
            "scores":{
                "harm":{"first_position":0,"values":[0.1,0.2,0.3,0.99]},
                "decode_only":{"first_position":3,"values":[0.5]}
            }
        }}}]})
        .to_string();
        let extracted = extract_prefill_probe_scores(vllm.as_bytes()).unwrap();
        assert_eq!(extracted.len(), 1);
        assert_eq!(
            extracted["harm"],
            json!({"first_position": 0, "values": [0.1, 0.2, 0.3]})
        );

        let sse = format!(
            "data:{}\n\ndata: [DONE]\n\n",
            json!({"choices":[{"index":0,"delta":{"monitoring":{"scores":{"harm":{"first_position":0,"values":[0.1,0.2]}}}}}]}),
        );
        assert_eq!(
            extract_prefill_probe_scores(sse.as_bytes()).unwrap()["harm"],
            json!({"first_position": 0, "values": [0.1, 0.2]})
        );

        let gen = json!({"meta_info":{"prompt_probe_scores":{"harm":[0.1,0.2]}}}).to_string();
        assert_eq!(
            extract_prefill_probe_scores(gen.as_bytes()).unwrap()["harm"],
            json!({"first_position": 0, "values": [0.1, 0.2]})
        );
    }

    #[test]
    fn merge_aligns_contiguously_and_never_duplicates_onto_chunk_1() {
        let scores = |vals: Value| -> Option<ProbeScoresMap> {
            Some(
                serde_json::from_value(json!({"harm":{"first_position":0,"values":vals}})).unwrap(),
            )
        };
        let chunk = |fp: u64, vals: Value| json!({"choices":[{"index":0,"delta":{"monitoring":{"scores":{"harm":{"first_position":fp,"values":vals}}}}}]});

        let mut pending = scores(json!([0.1, 0.2, 0.3, 0.99]));
        let mut heartbeat = json!({"choices": []});
        assert!(!merge_probe_scores_streaming_chunk(
            &mut pending,
            &mut heartbeat
        ));
        assert!(pending.is_some());

        let mut c0 = chunk(3, json!([0.4]));
        assert!(merge_probe_scores_streaming_chunk(&mut pending, &mut c0));
        assert!(pending.is_none());
        assert_eq!(
            c0.pointer("/choices/0/delta/monitoring/scores/harm"),
            Some(&json!({"first_position": 0, "values": [0.1, 0.2, 0.3, 0.4]}))
        );

        // Decode already returned first_position: 0 -> skip AND consume so chunk 1 stays untouched.
        let mut pending = scores(json!([0.1, 0.2]));
        let mut local0 = chunk(0, json!([0.1, 0.2, 0.3]));
        assert!(!merge_probe_scores_streaming_chunk(
            &mut pending,
            &mut local0
        ));
        assert!(pending.is_none());
        let mut local1 = chunk(3, json!([0.4]));
        assert!(!merge_probe_scores_streaming_chunk(
            &mut pending,
            &mut local1
        ));
        assert_eq!(
            local1.pointer("/choices/0/delta/monitoring/scores/harm"),
            Some(&json!({"first_position": 3, "values": [0.4]}))
        );
    }

    #[test]
    fn strip_goodfire_probe_handles_bytes_and_sse_frames() {
        let (stripped, modified) = strip_goodfire_probe_from_bytes(Bytes::from_static(
            br#"{"id":"1","kv_transfer_params":{"goodfire_probe":{"h":"x"}},"choices":[]}"#,
        ));
        assert!(modified);
        assert_eq!(
            serde_json::from_slice::<Value>(&stripped)
                .unwrap()
                .get("kv_transfer_params"),
            None
        );

        let clean = Bytes::from_static(br#"{"id":"2","choices":[]}"#);
        assert_eq!(
            strip_goodfire_probe_from_bytes(clean.clone()),
            (clean, false)
        );

        let mut enc = SseEncoder::new();
        let multi = strip_goodfire_probe_from_sse_frame(
            b"event: message\ndata:{\"id\":\"2\",\"kv_transfer_params\":{\"goodfire_probe\":{\"h\":\"y\"}}}\n\n",
            &mut enc,
        )
        .unwrap();
        let out = std::str::from_utf8(&multi).unwrap();
        assert!(
            out.starts_with("event: message\n") && !out.contains("goodfire_probe"),
            "{out}"
        );

        // Mentioning "goodfire_probe" in assistant text must NOT be stripped.
        assert!(strip_goodfire_probe_from_sse_frame(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"goodfire_probe\"}}]}\n\n",
            &mut enc,
        )
        .is_none());
    }
}
