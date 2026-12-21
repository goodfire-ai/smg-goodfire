# Monitoring

smg can monitor `/v1/chat/completions` with rules over the probe scores of an engine,
and can attach an LLM judge to any rule as a second check on a flagged response.
Monitoring is off until you give `--monitor-rules`. `--monitor-rules` refuses
`--enable-rl`, whose `/v1/rl/engine/*` passthrough reaches engine routes around the
monitor.

A monitored chat request may carry only the OpenAI chat fields and the extensions in
goodfire-monitor's `chat::CHAT_FIELDS`, with only thinking controls in
`chat_template_kwargs`. A request with caller token ids (`input_ids`,
`kv_transfer_params`, `nvext`) or engine fields (`lora_path`, `chat_template`,
`return_hidden_states` and others) gets 400 `invalid_monitor_request` and never reaches
the engine.

## Building

The monitor router uses `goodfire-monitor`, the client of the model monitoring protocol
(MMP). The rules file format and its parser live in the crate's `rules` module, so other
gateways read the same file.

```sh
cargo build --release --bin smg
```

## What smg needs from the engine

- `delta.monitoring` on every chat delta. Its `events` (`{monitor: value}`) drive the
  rules.
- Each output streamed when it is generated. A token gets its score from the forward
  pass that reads it, so the last token of an output gets its event with the next
  output. The engine sends that last token as a delta of its own.

The event threshold of the engine is a floor: below it the engine sends no event. A rule
fires (or arms its judge) strictly above its own `threshold`. Set
`event_threshold = -1e9` in the engine's `mmp.toml` so `rules.toml` owns all operating
thresholds without restarting GPU workers.

Only HTTP workers are supported (both unified and disaggregated prefill/decode via
`--pd-disaggregation`). `--monitor-rules` with gRPC or ZMQ workers fails startup,
because those routers do not pass the stream through.

### Disaggregated prefill/decode (PD)

With `--pd-disaggregation` on HTTP workers (`PDRouter`), smg:

- Forwards `requested_monitors` to both Prefill and Decode workers.
- Harvests `kv_transfer_params["goodfire_probe"]` from the Prefill response and merges
  it into the Decode request across vLLM PD connectors (`NIXL`, `Mooncake`, `LMCache`,
  `MoRI-IO`), and strips `goodfire_probe` before client responses leave the router.
- When `return_probe_scores: true` is sent (passthrough or monitored), merges Prefill's
  HTTP prompt `scores` (`0..L_prompt - 1`) into Decode's chunk 0 `delta.monitoring.scores`
  (and non-streaming `message.monitoring.scores`).

## Rules

`--monitor-rules` accepts a local `rules.toml` file, a local pack directory, or a
Hugging Face repo spec (`org/repo[@rev][:subpath]`, defaulting to `rules.toml`), such
as `Goodfire/Kimi-K3.1-monitors`:

```sh
smg --worker-urls http://engine:30000 --monitor-rules Goodfire/Kimi-K3.1-monitors
```

[`goodfire-monitor/README.md`](https://github.com/goodfire-ai/goodfire-monitor/blob/main/README.md) shows every key.
smg asks the engine for the monitors that the rules name (`requested_monitors`). It
always streams from the engine, and folds the stream into one completion for a client
that does not stream.

Each `[[rules]]` entry specifies:

- `monitor` (required): probe monitor name.
- `action` (required): `"stop"` or `"log"`.
- `threshold` (optional): fire / arm strictly above this value; omit to match every event.
- `blocking` (optional): defaults to `true` for `action = "stop"` and `false` for
  `action = "log"`.
- `judge` (optional table): when omitted, the probe fires the rule directly; when set,
  the probe arms the judge and the rule fires only when the judge returns
  `flagged: true` (or `on_error = "stop"` triggers on error).

What a client sees:

- `monitoring` never reaches a client.
- `stop`: the response ends with `finish_reason: "content_filter"`. A blocking rule holds
  the segment it flags until its evaluation completes. A blocking `stop` rule with no
  `[session]` settings holds one clean segment, so the token whose event stops the
  response is not sent. With `content_filter_message`, the filtered response text is that
  message (requires `[session] hold = "full"`).
- `log`: records the event through `tracing` (target `goodfire_monitor`). The response
  does not change. With a non-blocking judge (`blocking = false`), output streams and
  only the finish waits for pending judges so `monitor_decisions` is complete.
- `expose_scores = true`: each streamed delta carries its events as
  `delta.monitor_scores`, and the finish carries a summary for each monitor in
  `monitor_scores` on the choice.
- `expose_decisions = true`: the finished choice carries `monitor_decisions`, one entry
  for each confirmed firing rule: `{"rule": N, "monitor": "...", "action": "stop" | "log"}`
  where `rule` is its 1-based position among the `[[rules]]` blocks. Probe false positives
  cleared by a judge emit nothing. An empty list means no rule fired.

Clients cannot set `requested_monitors`: smg removes it.

With `--monitor-rules`, smg monitors `/v1/chat/completions` only. It refuses every
other route that reaches a model with `403` and error code `route_not_monitored`:
`/generate`, `/v1/completions`, `/v1/responses`, `/v1/messages`,
`/v1/messages/count_tokens`, `/v1/embeddings`, `/v1/classify`, `/v1/rerank`, `/rerank`,
`/v1/decisions`, `/v1/systemone`, `/v1/interactions`, `/v1/audio/transcriptions` and the
`/v1/realtime` routes. Health checks, `/get_model_info` and `/get_server_info` pass
through.

## Judges

A judge is a second check on a probe. The probe scores every segment. When it fires,
smg sends the exchange to an OpenAI-compatible chat completions endpoint and reads a
verdict. If `flagged` is `true`, the rule fires (stopping with `content_filter` on
`action = "stop"`, or recording the confirmed `log` decision on `action = "log"`).

```mermaid
sequenceDiagram
    participant C as Client
    participant S as smg
    participant E as Inference engine
    participant J as Judge endpoint
    C->>S: chat request
    S->>E: request + requested_monitors
    E-->>S: chunks with monitor events
    Note over S: probe event above rule threshold
    S->>J: system prompt + exchange
    J-->>S: {"flagged": bool, "reason": string}
    S-->>C: response (with monitor_decisions), or content_filter on stop
```

[`goodfire-monitor/README.md`](https://github.com/goodfire-ai/goodfire-monitor/blob/main/README.md) shows an optional top-level `[judge]` table for
shared defaults (`base_url`, `model`, `api_key_env`, `timeout_seconds`, `params`, `at`,
`on_error`, `exclude_reasoning`) plus per-rule `judge = { ... }` tables (or
`[rules.judge]` subtables). Any key set in a rule's `judge` overrides the top-level
default; if both set `params`, they are merged with rule keys winning. Legacy top-level
`[[judge]]` arrays are rejected.

| Key | Default | Meaning |
| --- | --- | --- |
| `base_url` | required | The API root, for example `http://judge:30000/v1` or `https://openrouter.ai/api/v1`. smg posts to `<base_url>/chat/completions`. |
| `model` | required | The `model` of the judge request. |
| `api_key_env` | none | The environment variable with the bearer token. Without it, smg sends no `Authorization` header. |
| `timeout_seconds` | `60` | The time limit for one judge call. |
| `at` | `"end_of_turn"` | `"end_of_turn"` judges the complete turn. `"firing"` judges the request and the response through the flagged segment, as soon as the probe fires. Output after an allow is not judged. |
| `on_error` | `"stop"` for `stop` rules, `"allow"` for `log` rules | What a failed call, or an answer that is not a verdict, means: `"stop"` or `"allow"`. |
| `system_prompt` | required | The judge's instructions, inline. |
| `system_prompt_file` | none | A file with the instructions, relative to the rules file. Set this or `system_prompt`. |
| `params` | none | More fields for the request body, sent as they are: `temperature`, `max_tokens`, `response_format`, OpenRouter's `provider`. `model`, `messages` and `stream` are the judge's own. |
| `exclude_reasoning` | `false` | Leave the response's reasoning out of the exchange. |

The request has two messages. The system message is the system prompt. The user
message is the exchange as JSON: `monitor` and `value` of the firing, `conversation`
(the request's messages) and `response` (the assistant message so far, with tool calls
and reasoning). The system prompt must explain this and ask for
`{"flagged": bool, "reason": string}` (legacy `"stop"` is also accepted as an alias;
if both keys appear they must agree). smg accepts the object inside prose or a code
fence. Any other answer goes to `on_error`.

smg checks judges at startup and does not start when a judge has an unknown key, an
empty prompt, a missing prompt file, a `base_url` that is not http or https, or an
`api_key_env` that is unset or empty. smg reads the key once, at startup.

A blocking rule (`blocking = true`), like a blocking `stop` rule, holds one clean
segment when `[session]` is not set. With `blocking = false`, output streams and only
the finish waits for pending judges.

Each verdict is one `tracing` line, `judge verdict`, at info level under target
`goodfire_monitor`, with `request_id`, `monitor`, `value`, `position`, `flagged`,
`action`, and `reason`. A call that gives no verdict also logs a warning, `judge gave no
usable verdict`, with the error. smg does not send raw verdicts to the client.

smg makes one attempt for each judge call. A judge runs at most once for each response.
