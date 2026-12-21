//! A router wrapper that monitors chat completions.

use std::{
    any::Any,
    collections::{BTreeMap, HashMap},
    fmt,
    sync::Arc,
};

use async_trait::async_trait;
use axum::{
    body::{Body, BodyDataStream},
    extract::Request,
    http::{header::CONTENT_TYPE, HeaderMap, StatusCode},
    response::{IntoResponse, Json, Response},
};
use bytes::Bytes;
use futures_util::StreamExt;
use goodfire_monitor::{
    adapter::StreamAdapter,
    chat::{self, ChatChunk, ChatRequest, OpenAiChat},
    Error as MonitorError, MonitorEvent, MonitorRegistry, MonitorSession, SessionConfig, Status,
    StopSink, Ticket,
};
use openai_protocol::{
    chat::ChatCompletionRequest,
    classify::ClassifyRequest,
    completion::CompletionRequest,
    decisions::DecisionsRequest,
    embedding::EmbeddingRequest,
    generate::GenerateRequest,
    interactions::InteractionsRequest,
    messages::{CountMessageTokensRequest, CreateMessageRequest},
    realtime_session::{
        RealtimeClientSecretCreateRequest, RealtimeSessionCreateRequest,
        RealtimeTranscriptionSessionCreateRequest,
    },
    rerank::RerankRequest,
    responses::ResponsesRequest,
    systemone::SystemOneRequest,
    transcription::{AudioFile, TranscriptionRequest},
};
use serde_json::{json, Value};
use smg_external_router::sse::{build_sse_response, sse_channel, SseSender};
use tokio::{
    sync::mpsc,
    task::{AbortHandle, JoinSet},
};
use tracing::{debug, error, info, warn};

use super::{decisions::client_decisions, fold::fold_chunks, MonitorRules};
use crate::{
    middleware::{RequestId, TenantRequestMeta},
    routers::{
        common::body_policy::REASON_MONITORED, error as route_error, BodyPolicy, RouterTrait,
    },
};

/// The upstream request field naming the monitors the engine runs for the request.
const REQUESTED_MONITORS: &str = "requested_monitors";
/// The request field asking the engine for its per-request meta info, which it refuses on
/// a streamed chat completion.
const RETURN_META_INFO: &str = "return_meta_info";

/// Wraps a router and enforces monitor rules on its chat completions. Health checks and
/// server or model info routes pass through; every other model route is refused with
/// `403 route_not_monitored`. The wrapped router must relay the backend's SSE bytes
/// verbatim.
pub struct MonitorRouter {
    inner: Arc<dyn RouterTrait>,
    registry: MonitorRegistry<OpenAiChat>,
    config: SessionConfig,
    /// Return monitor scores to the client (`expose_scores` in the rules).
    expose_scores: bool,
    /// Return the rules that fired to the client (`expose_decisions` in the rules).
    expose_decisions: bool,
    /// Replacement assistant text for a filtered response. Rules validation requires
    /// full holding whenever this is set, so the replacement is the only visible text.
    content_filter_message: Option<String>,
}

impl MonitorRouter {
    pub fn from_rules(inner: Arc<dyn RouterTrait>, rules: &MonitorRules) -> Result<Self, String> {
        Ok(Self::with_registry(
            inner,
            rules,
            super::rules::registry(rules)?,
        ))
    }

    /// The router over `registry`, which must be built from `rules`.
    pub(super) fn with_registry(
        inner: Arc<dyn RouterTrait>,
        rules: &MonitorRules,
        registry: MonitorRegistry<OpenAiChat>,
    ) -> Self {
        // `MonitorRules::parse` has validated the session
        Self {
            inner,
            registry,
            config: rules.session.clone(),
            expose_scores: rules.expose_scores,
            expose_decisions: rules.expose_decisions,
            content_filter_message: rules.content_filter_message.clone(),
        }
    }

    /// The monitors the engine is asked for, in registration order.
    pub fn monitors(&self) -> Vec<String> {
        self.registry.names()
    }

    async fn monitored_chat(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: Arc<ChatCompletionRequest>,
        model_id: &str,
    ) -> Response {
        // MMP needs positional events, so the backend always streams; non-streaming
        // callers get the released stream folded back into one completion.
        let folded = !body.stream;
        let include_usage =
            folded || body.stream_options.as_ref().and_then(|o| o.include_usage) == Some(true);
        let mut request: ChatRequest = match convert(&*body) {
            Ok(request) => request,
            Err(error) => return route_error::internal_error("monitor_request", error),
        };
        // the rules decide which monitors run: a client's own selection could leave out
        // the monitors a rule needs, and with them the rule.
        request.other.remove(REQUESTED_MONITORS);
        // the engine is always streamed from, and refuses meta info on a stream.
        request.other.remove(RETURN_META_INFO);
        let request_id = request_id(tenant_meta);
        let (stop_tx, stop_rx) = mpsc::unbounded_channel();
        let sink: StopSink = Arc::new(move |reason| {
            let _ = stop_tx.send(reason);
        });
        let started = chat::upstream_body(&request, self.registry.names()).and_then(|upstream| {
            MonitorSession::new(
                OpenAiChat,
                request_id.clone(),
                request,
                self.registry.clone(),
                self.config.clone(),
                sink,
            )
            .map(|session| (upstream, session))
        });
        let (upstream, mut session) = match started {
            Ok(started) => started,
            Err(error) => {
                return route_error::bad_request("invalid_monitor_request", error.to_string())
            }
        };
        let upstream: ChatCompletionRequest = match convert(&upstream) {
            Ok(upstream) => upstream,
            Err(error) => return route_error::internal_error("monitor_request", error),
        };
        drop(body);

        let response = self
            .inner
            .route_chat(headers, tenant_meta, Arc::new(upstream), model_id)
            .await;
        if !response.status().is_success() {
            return response;
        }
        if !is_event_stream(response.headers()) {
            warn!(
                request_id,
                content_type = ?response.headers().get(CONTENT_TYPE),
                "monitored backend answered a streaming chat request without SSE"
            );
            return route_error::bad_gateway(
                "monitor_upstream_not_streaming",
                "monitored chat completions require an SSE stream from the backend",
            );
        }

        let mut upstream = Some(response.into_body().into_data_stream());
        if folded {
            let mut egress = FoldEgress {
                expose_scores: self.expose_scores,
                content_filter_message: self.content_filter_message.clone(),
                ..FoldEgress::default()
            };
            let result = pump(&mut session, &mut upstream, stop_rx, &mut egress).await;
            let done = matches!(result, Ok(Exit::Done));
            let decisions =
                (self.expose_decisions && done).then(|| client_decisions(&session.decisions()));
            return finish_fold(egress.chunks, egress.scores, decisions, result.map(|_| ()));
        }

        let (tx, rx) = sse_channel();
        let expose_scores = self.expose_scores;
        let expose_decisions = self.expose_decisions;
        let content_filter_message = self.content_filter_message.clone();
        #[expect(
            clippy::disallowed_methods,
            reason = "fire-and-forget stream relay; gateway shutdown need not wait for individual stream forwarding"
        )]
        tokio::spawn(async move {
            let mut egress = StreamEgress {
                tx,
                include_usage,
                expose_scores,
                expose_decisions,
                content_filter_message,
                held: Vec::new(),
            };
            let result = pump(&mut session, &mut upstream, stop_rx, &mut egress).await;
            let done = matches!(result, Ok(Exit::Done));
            if expose_decisions {
                let decisions = done.then(|| client_decisions(&session.decisions()));
                if egress.release(decisions.as_ref()).await {
                    finish_stream(&egress.tx, result.map(|_| ())).await;
                }
            } else {
                finish_stream(&egress.tx, result.map(|_| ())).await;
            }
        });
        build_sse_response(rx)
    }
}

impl fmt::Debug for MonitorRouter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MonitorRouter")
            .field("inner", &self.inner)
            .field("monitors", &self.registry.names())
            .field("config", &self.config)
            .field(
                "content_filter_message",
                &self.content_filter_message.is_some(),
            )
            .finish()
    }
}

/// Gateway and SDK request types share the wire form; serde is the bridge.
fn convert<T: serde::Serialize, U: serde::de::DeserializeOwned>(value: &T) -> Result<U, String> {
    serde_json::to_value(value)
        .and_then(serde_json::from_value)
        .map_err(|e| format!("chat request conversion failed: {e}"))
}

/// The middleware's request id, so monitor events share the id of the access log; a
/// fresh one only when the router runs without the middleware.
fn request_id(tenant_meta: &TenantRequestMeta) -> String {
    tenant_meta
        .extension::<RequestId>()
        .map(|id| id.0.as_str())
        .filter(|id| !id.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| uuid::Uuid::now_v7().to_string())
}

fn is_event_stream(headers: &HeaderMap) -> bool {
    headers
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.trim_start().starts_with("text/event-stream"))
}

/// Where released chunks go. `emit` returns `Ok(false)` once the client is gone.
/// `events` is every event the session has seen, withheld segments included.
trait Egress {
    async fn emit(
        &mut self,
        chunk: ChatChunk,
        events: &[MonitorEvent],
    ) -> Result<bool, MonitorError>;
}

struct StreamEgress {
    tx: SseSender,
    include_usage: bool,
    expose_scores: bool,
    expose_decisions: bool,
    content_filter_message: Option<String>,
    /// With decisions exposed: the finish chunk and every chunk after it, which wait for
    /// the decisions ([`StreamEgress::release`]).
    held: Vec<Value>,
}

impl StreamEgress {
    /// Send the held chunks, the finish carrying `decisions` on each finished choice.
    /// Returns false once the client is gone.
    async fn release(&mut self, decisions: Option<&Value>) -> bool {
        for mut chunk in std::mem::take(&mut self.held) {
            if let (Some(decisions), Some(choices)) = (
                decisions,
                chunk.get_mut("choices").and_then(Value::as_array_mut),
            ) {
                for choice in choices {
                    if choice.get("finish_reason").is_some_and(|f| !f.is_null()) {
                        choice["monitor_decisions"] = decisions.clone();
                    }
                }
            }
            let Ok(payload) = serde_json::to_vec(&chunk) else {
                continue;
            };
            if !send_frame(&self.tx, &payload).await {
                return false;
            }
        }
        true
    }
}
impl Egress for StreamEgress {
    async fn emit(
        &mut self,
        mut chunk: ChatChunk,
        events: &[MonitorEvent],
    ) -> Result<bool, MonitorError> {
        replace_filtered_content(&mut chunk, self.content_filter_message.as_deref());
        // The SDK chunk serializes in client form: MMP annotations are never written,
        // so exposed scores are read off the chunk first and written back after.
        let scores = if self.expose_scores {
            OpenAiChat.monitor_values(&chunk)?
        } else {
            Vec::new()
        };
        let finish = chunk.choices.iter().any(|c| c.finish_reason.is_some());
        let Some(chunk) = chat::client_chunk(chunk, self.include_usage) else {
            return Ok(true);
        };
        let payload = if self.expose_scores || self.expose_decisions {
            let mut value = serde_json::to_value(&chunk)
                .map_err(|e| MonitorError::Protocol(format!("cannot serialize chunk: {e}")))?;
            if self.expose_scores {
                let summary = finish.then(|| score_summary(events));
                expose_chunk_scores(&mut value, &scores, summary.as_ref());
            }
            if self.expose_decisions && (finish || !self.held.is_empty()) {
                self.held.push(value);
                return Ok(true);
            }
            serde_json::to_vec(&value)
        } else {
            serde_json::to_vec(&chunk)
        }
        .map_err(|e| MonitorError::Protocol(format!("cannot serialize chunk: {e}")))?;
        Ok(send_frame(&self.tx, &payload).await)
    }
}

#[derive(Default)]
struct FoldEgress {
    chunks: Vec<ChatChunk>,
    expose_scores: bool,
    content_filter_message: Option<String>,
    /// The score summary taken when the finish was released.
    scores: Option<Value>,
}
impl Egress for FoldEgress {
    async fn emit(
        &mut self,
        mut chunk: ChatChunk,
        events: &[MonitorEvent],
    ) -> Result<bool, MonitorError> {
        replace_filtered_content(&mut chunk, self.content_filter_message.as_deref());
        if self.expose_scores && chunk.choices.iter().any(|c| c.finish_reason.is_some()) {
            self.scores = Some(score_summary(events));
        }
        self.chunks.extend(chat::client_chunk(chunk, true));
        Ok(true)
    }
}

/// Replace the filtered finish delta. The rules require full hold with this message, so
/// no earlier model text reached the client.
fn replace_filtered_content(chunk: &mut ChatChunk, message: Option<&str>) {
    let Some(message) = message else {
        return;
    };
    for choice in &mut chunk.choices {
        if choice.finish_reason.as_deref() != Some("content_filter") {
            continue;
        }
        choice.delta.content = Some(message.to_owned());
        choice.delta.reasoning_content = None;
        choice.delta.other.clear();
        choice
            .delta
            .other
            .insert("role".to_owned(), json!("assistant"));
    }
}

/// `{monitor: {"max": S, "values": [[position, S], ...]}}` over `events`, in order.
fn score_summary(events: &[MonitorEvent]) -> Value {
    let mut by_monitor: BTreeMap<&str, (f64, Vec<Value>)> = BTreeMap::new();
    for event in events {
        let (max, values) = by_monitor
            .entry(event.monitor.as_str())
            .or_insert((f64::NEG_INFINITY, Vec::new()));
        *max = max.max(event.value);
        values.push(json!([event.position, event.value]));
    }
    by_monitor
        .into_iter()
        .map(|(monitor, (max, values))| (monitor.to_owned(), json!({"max": max, "values": values})))
        .collect::<serde_json::Map<_, _>>()
        .into()
}

/// Write the segment's scores back into the delta (requests are n=1), and the summary
/// onto the choice of a finish chunk.
fn expose_chunk_scores(chunk: &mut Value, scores: &[(String, f64)], summary: Option<&Value>) {
    let Some(choice) = chunk.pointer_mut("/choices/0") else {
        return;
    };
    if !scores.is_empty() {
        let scores: serde_json::Map<_, _> = scores
            .iter()
            .map(|(name, v)| (name.clone(), json!(v)))
            .collect();
        choice["delta"]["monitor_scores"] = scores.into();
    }
    if let Some(summary) = summary {
        choice["monitor_scores"] = summary.clone();
    }
}

async fn send_frame(tx: &SseSender, payload: &[u8]) -> bool {
    let mut frame = Vec::with_capacity(payload.len() + 8);
    frame.extend_from_slice(b"data: ");
    frame.extend_from_slice(payload);
    frame.extend_from_slice(b"\n\n");
    tx.send(Ok(Bytes::from(frame))).await.is_ok()
}

async fn finish_stream(tx: &SseSender, result: Result<(), MonitorError>) {
    if let Err(error) = result {
        error!(%error, "monitored chat stream failed");
        let payload = serde_json::json!({
            "error": {"message": error.to_string(), "type": "monitor_error"}
        });
        let payload = serde_json::to_vec(&payload).unwrap_or_default();
        if !send_frame(tx, &payload).await {
            return;
        }
    }
    let _ = tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
}

fn finish_fold(
    chunks: Vec<ChatChunk>,
    scores: Option<Value>,
    decisions: Option<Value>,
    result: Result<(), MonitorError>,
) -> Response {
    if let Err(error) = result {
        return error_response(error);
    }
    let completion = match fold_chunks(&chunks) {
        Ok(completion) => completion,
        Err(error) => return error_response(MonitorError::Protocol(error)),
    };
    if scores.is_none() && decisions.is_none() {
        return Json(completion).into_response();
    }
    match serde_json::to_value(&completion) {
        Ok(mut value) => {
            if let Some(choice) = value.pointer_mut("/choices/0") {
                if let Some(scores) = scores {
                    choice["monitor_scores"] = scores;
                }
                if let Some(decisions) = decisions {
                    choice["monitor_decisions"] = decisions;
                }
            }
            Json(value).into_response()
        }
        Err(error) => error_response(MonitorError::Protocol(format!(
            "cannot serialize completion: {error}"
        ))),
    }
}

fn error_response(error: MonitorError) -> Response {
    error!(%error, "monitored chat completion failed");
    match error {
        MonitorError::Callback(_) => {
            route_error::internal_error("monitor_callback_failed", error.to_string())
        }
        MonitorError::Configuration(_) => {
            route_error::bad_request("invalid_monitor_request", error.to_string())
        }
        MonitorError::Protocol(_) | MonitorError::Closed => {
            route_error::bad_gateway("monitor_upstream_invalid", error.to_string())
        }
    }
}

async fn next_bytes(upstream: &mut Option<BodyDataStream>) -> Option<Result<Bytes, axum::Error>> {
    match upstream {
        Some(stream) => stream.next().await,
        None => std::future::pending().await,
    }
}

/// How the host loop ended, short of an error.
#[derive(Clone, Copy)]
enum Exit {
    /// The response completed or was stopped; the session's status says which.
    Done,
    ClientGone,
}

/// Feeds the session, runs its callbacks and forwards released output until the response
/// completes, is stopped, or the client disconnects.
async fn pump<E: Egress>(
    session: &mut MonitorSession<OpenAiChat>,
    upstream: &mut Option<BodyDataStream>,
    mut stops: mpsc::UnboundedReceiver<String>,
    egress: &mut E,
) -> Result<Exit, MonitorError> {
    // Dropping the upstream stream is what cancels the backend request; the caller
    // drops what is left of it.
    let mut callbacks: JoinSet<(Ticket, Result<(), MonitorError>)> = JoinSet::new();
    let mut handles: HashMap<Ticket, AbortHandle> = HashMap::new();
    loop {
        let step = tokio::select! {
            biased;
            // Stops first: a callback's stop must be applied before its completion,
            // or the completion releases the output it meant to withhold.
            reason = stops.recv() => match reason {
                Some(reason) => session.stop(reason)?,
                None => return Err(MonitorError::Protocol("stop channel closed".into())),
            },
            joined = callbacks.join_next(), if !callbacks.is_empty() => match joined {
                Some(Ok((ticket, result))) => {
                    handles.remove(&ticket);
                    session.complete(ticket, result)?
                }
                Some(Err(join)) if join.is_cancelled() => continue,
                Some(Err(join)) => {
                    return Err(MonitorError::Callback(format!("callback panicked: {join}")))
                }
                None => continue,
            },
            item = next_bytes(upstream), if upstream.is_some() => match item {
                Some(Ok(bytes)) => session.push_bytes(&bytes)?,
                Some(Err(error)) => {
                    return Err(MonitorError::Protocol(format!("upstream body failed: {error}")))
                }
                None => {
                    *upstream = None;
                    session.end_of_input()?
                }
            },
            else => return Err(MonitorError::Protocol("monitor session stalled".into())),
        };
        for chunk in step.release {
            if !egress.emit(chunk, session.events()).await? {
                debug!(request_id = session.request_id(), "client disconnected");
                return Ok(Exit::ClientGone);
            }
        }
        for dispatch in step.dispatch {
            let (ticket, future) = dispatch.into_future();
            let handle = callbacks.spawn(async move { (ticket, future.await) });
            handles.insert(ticket, handle);
        }
        for ticket in step.abort {
            if let Some(handle) = handles.remove(&ticket) {
                handle.abort();
            }
        }
        match session.status() {
            Status::Streaming => {}
            Status::Complete => return Ok(Exit::Done),
            Status::Stopped { reason } => {
                info!(
                    request_id = session.request_id(),
                    reason, "response stopped by monitor"
                );
                return Ok(Exit::Done);
            }
            Status::Failed => return Err(MonitorError::Callback("session failed".into())),
        }
    }
}

/// The error code of a route refused while monitor rules are set.
const ROUTE_NOT_MONITORED: &str = "route_not_monitored";

/// A refusal for `route`: only chat completions are monitored, so every other route
/// that reaches a model is closed rather than served without the rules.
fn not_monitored(route: &str) -> Response {
    route_error::create_error(
        StatusCode::FORBIDDEN,
        ROUTE_NOT_MONITORED,
        format!(
            "{route} is not available on this gateway: monitor rules are set and only \
             /v1/chat/completions is monitored"
        ),
    )
}

/// Chat completions are monitored. Health and server or model info pass through to the
/// wrapped router. Every other route is refused with 403 `route_not_monitored`.
#[async_trait]
impl RouterTrait for MonitorRouter {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn router_type(&self) -> &'static str {
        self.inner.router_type()
    }

    fn is_pd_mode(&self) -> bool {
        self.inner.is_pd_mode()
    }

    fn request_body_policy(&self) -> BodyPolicy {
        BodyPolicy::MustBuffer(REASON_MONITORED)
    }

    async fn health_generate(&self, req: Request<Body>) -> Response {
        self.inner.health_generate(req).await
    }

    async fn get_server_info(&self, req: Request<Body>) -> Response {
        self.inner.get_server_info(req).await
    }

    async fn get_model_info(&self, req: Request<Body>) -> Response {
        self.inner.get_model_info(req).await
    }

    async fn route_generate(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: GenerateRequest,
        _model_id: &str,
    ) -> Response {
        not_monitored("/generate")
    }

    async fn route_chat(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: Arc<ChatCompletionRequest>,
        model_id: &str,
    ) -> Response {
        self.monitored_chat(headers, tenant_meta, body, model_id)
            .await
    }

    async fn route_completion(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: CompletionRequest,
        _model_id: &str,
    ) -> Response {
        not_monitored("/v1/completions")
    }

    async fn route_responses(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: ResponsesRequest,
        _model_id: &str,
    ) -> Response {
        not_monitored("/v1/responses")
    }

    async fn cancel_response(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _response_id: &str,
    ) -> Response {
        not_monitored("/v1/responses")
    }

    async fn route_embeddings(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: EmbeddingRequest,
        _model_id: &str,
    ) -> Response {
        not_monitored("/v1/embeddings")
    }

    async fn route_classify(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: ClassifyRequest,
        _model_id: &str,
    ) -> Response {
        not_monitored("/v1/classify")
    }

    async fn route_decisions(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: DecisionsRequest,
        _model_id: &str,
    ) -> Response {
        not_monitored("decisions")
    }

    async fn route_systemone(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: SystemOneRequest,
        _model_id: &str,
    ) -> Response {
        not_monitored("systemone")
    }

    async fn route_audio_transcriptions(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: &TranscriptionRequest,
        _audio: AudioFile,
        _model_id: &str,
    ) -> Response {
        not_monitored("/v1/audio/transcriptions")
    }

    async fn route_rerank(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: RerankRequest,
        _model_id: &str,
    ) -> Response {
        not_monitored("rerank")
    }

    async fn route_messages(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: Arc<CreateMessageRequest>,
        _model_id: &str,
    ) -> Response {
        not_monitored("/v1/messages")
    }

    async fn route_messages_count_tokens(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: CountMessageTokensRequest,
        _model_id: &str,
    ) -> Response {
        not_monitored("/v1/messages/count_tokens")
    }

    async fn route_interactions(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: InteractionsRequest,
        _model_id: Option<&str>,
    ) -> Response {
        not_monitored("interactions")
    }

    async fn route_realtime_session(
        &self,
        _headers: Option<&HeaderMap>,
        _body: &RealtimeSessionCreateRequest,
    ) -> Response {
        not_monitored("/v1/realtime/sessions")
    }

    async fn route_realtime_client_secret(
        &self,
        _headers: Option<&HeaderMap>,
        _body: &RealtimeClientSecretCreateRequest,
    ) -> Response {
        not_monitored("/v1/realtime/client_secrets")
    }

    async fn route_realtime_transcription_session(
        &self,
        _headers: Option<&HeaderMap>,
        _body: &RealtimeTranscriptionSessionCreateRequest,
    ) -> Response {
        not_monitored("/v1/realtime/transcription_sessions")
    }

    async fn route_realtime_ws(&self, _req: Request<Body>, _model_id: &str) -> Response {
        not_monitored("/v1/realtime")
    }

    async fn route_realtime_webrtc(&self, _req: Request<Body>, _model_id: &str) -> Response {
        not_monitored("/v1/realtime/calls")
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use http_body_util::BodyExt;
    use serde_json::{json, Value};
    use smg_external_router::tenant::{RouteRequestMeta, TenantKey};

    use super::*;

    /// Answers every chat request with a canned body and records what it was asked.
    #[derive(Debug)]
    struct FakeBackend {
        status: StatusCode,
        content_type: &'static str,
        frames: Vec<Vec<u8>>,
        /// Each frame is a body chunk of its own after a gap, so the pump processes one
        /// before the next arrives; else the body is one chunk.
        incremental: bool,
        seen: Mutex<Vec<ChatCompletionRequest>>,
    }
    impl FakeBackend {
        /// `chunks`, then [DONE].
        fn new(chunks: &[Value], incremental: bool) -> Arc<Self> {
            let mut frames: Vec<Vec<u8>> = chunks
                .iter()
                .map(|c| format!("data: {c}\n\n").into_bytes())
                .collect();
            frames.push(b"data: [DONE]\n\n".to_vec());
            Arc::new(Self {
                status: StatusCode::OK,
                content_type: "text/event-stream; charset=utf-8",
                frames,
                incremental,
                seen: Mutex::new(Vec::new()),
            })
        }
    }
    #[async_trait]
    impl RouterTrait for FakeBackend {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn router_type(&self) -> &'static str {
            "fake"
        }
        async fn route_chat(
            &self,
            _headers: Option<&HeaderMap>,
            _tenant_meta: &TenantRequestMeta,
            body: Arc<ChatCompletionRequest>,
            _model_id: &str,
        ) -> Response {
            self.seen.lock().unwrap().push(Arc::unwrap_or_clone(body));
            let http = Response::builder()
                .status(self.status)
                .header(CONTENT_TYPE, self.content_type);
            if self.incremental {
                let stream =
                    futures_util::stream::iter(self.frames.clone()).then(|frame| async move {
                        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                        Ok::<Bytes, std::io::Error>(Bytes::from(frame))
                    });
                http.body(Body::from_stream(stream)).unwrap()
            } else {
                http.body(Body::from(self.frames.concat())).unwrap()
            }
        }
    }

    fn chunk(text: Option<&str>, flags: Value, finish: Option<&str>) -> Value {
        json!({"id":"chat-1","object":"chat.completion.chunk","created":1,"model":"mock","choices":[{"index":0,"delta":{"content":text,"monitoring":{"events":flags}},"finish_reason":finish}]})
    }
    fn usage() -> Value {
        json!({"id":"chat-1","object":"chat.completion.chunk","created":1,"model":"mock","choices":[],"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}})
    }
    fn request(stream: bool) -> ChatCompletionRequest {
        serde_json::from_value(json!({
            "model": "mock", "stream": stream,
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .unwrap()
    }
    fn rules(text: &str) -> MonitorRules {
        MonitorRules::parse(text).unwrap()
    }
    fn wrap(backend: Arc<dyn RouterTrait>, rules: &MonitorRules) -> MonitorRouter {
        MonitorRouter::from_rules(backend, rules).unwrap()
    }
    async fn call(router: &MonitorRouter, request: ChatCompletionRequest) -> (Response, String) {
        let meta = RouteRequestMeta::new(TenantKey::from("test-tenant"));
        let response = router
            .route_chat(None, &meta, Arc::new(request), "mock")
            .await;
        let (parts, body) = response.into_parts();
        let bytes = body.collect().await.unwrap().to_bytes();
        (
            Response::from_parts(parts, Body::empty()),
            String::from_utf8(bytes.to_vec()).unwrap(),
        )
    }
    fn frames(body: &str) -> Vec<String> {
        body.split("\n\n")
            .filter(|f| !f.is_empty())
            .map(|f| f.strip_prefix("data: ").unwrap().to_owned())
            .collect()
    }

    #[tokio::test]
    async fn streams_clean_output_with_mmp_stripped_and_opts_in_upstream() {
        let backend = FakeBackend::new(
            &[
                chunk(Some("hello"), json!({}), None),
                chunk(Some(" world"), json!({"harm": 0.2}), None),
                chunk(None, json!({}), Some("stop")),
                usage(),
            ],
            false,
        );
        let router = wrap(
            backend.clone(),
            &rules("[[rules]]\nmonitor='harm'\naction='stop'\nblocking=true\nthreshold=0.9"),
        );
        let (response, body) = call(&router, request(true)).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert!(is_event_stream(response.headers()));
        assert!(!body.contains("monitoring"), "{body}");
        let frames = frames(&body);
        assert_eq!(frames.len(), 4, "{frames:?}");
        let texts: Vec<Value> = frames[..3]
            .iter()
            .map(|f| {
                serde_json::from_str::<Value>(f).unwrap()["choices"][0]["delta"]["content"].clone()
            })
            .collect();
        assert_eq!(texts, vec![json!("hello"), json!(" world"), Value::Null]);
        assert_eq!(frames[3], "[DONE]");
        // usage was requested upstream but the client did not ask for it.
        assert!(!body.contains("total_tokens"));

        let seen = backend.seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert!(seen[0].stream);
        assert_eq!(seen[0].other["requested_monitors"], json!(["harm"]));
        assert_eq!(
            seen[0].stream_options.as_ref().unwrap().include_usage,
            Some(true)
        );
    }

    #[tokio::test]
    async fn a_client_cannot_choose_the_monitors() {
        let rules = rules("[[rules]]\nmonitor='harm'\naction='stop'\nblocking=true\nthreshold=0.9");
        for selection in [json!([]), json!(["other"])] {
            let backend = FakeBackend::new(&[chunk(Some("hi"), json!({}), Some("stop"))], false);
            let router = wrap(backend.clone(), &rules);
            let mut body = request(true);
            body.other
                .insert("requested_monitors".to_owned(), selection.clone());
            let (response, _) = call(&router, body).await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(
                backend.seen.lock().unwrap()[0].other["requested_monitors"],
                json!(["harm"]),
                "{selection}"
            );
        }
    }

    #[tokio::test]
    async fn caller_tokens_and_engine_fields_are_refused_before_the_engine() {
        let rules = rules("[[rules]]\nmonitor='harm'\naction='stop'\nblocking=true\nthreshold=0.9");
        for (field, value) in [
            ("input_ids", json!([1, 2, 3])),
            ("kv_transfer_params", json!({"prompt_token_ids": [1, 2, 3]})),
            ("nvext", json!({"token_data": [1, 2, 3]})),
            ("lora_path", json!("adapter")),
            ("return_hidden_states", json!(true)),
            ("session_params", json!({"id": "s"})),
            ("chat_template", json!("{{ messages }}")),
            ("chat_template_kwargs", json!({"add_special_tokens": true})),
        ] {
            let backend = FakeBackend::new(&[chunk(Some("hi"), json!({}), Some("stop"))], false);
            let router = wrap(backend.clone(), &rules);
            let body = serde_json::from_value(json!({"model": "mock", "stream": true,
                "messages": [{"role": "user", "content": "hello"}], field: value}))
            .unwrap();
            let (response, text) = call(&router, body).await;
            assert_eq!(
                response.status(),
                StatusCode::BAD_REQUEST,
                "{field}: {text}"
            );
            assert!(text.contains(field), "{text}");
            assert!(
                backend.seen.lock().unwrap().is_empty(),
                "{field} reached the engine"
            );
        }
    }

    #[tokio::test]
    async fn a_filtered_response_is_only_the_configured_assistant_message() {
        let rules = rules(
            "content_filter_message=\"I can't assist with that request.\"\n\
             [session]\nhold='full'\n\
             [[rules]]\nmonitor='harm'\naction='stop'\nblocking=true",
        );
        let chunks = [
            chunk(Some("hidden prefix"), json!({}), None),
            chunk(Some(" hidden harmful output"), json!({"harm": 1.0}), None),
            chunk(None, json!({}), Some("stop")),
        ];
        for stream in [true, false] {
            let router = wrap(FakeBackend::new(&chunks, true), &rules);
            let (response, body) = call(&router, request(stream)).await;
            assert_eq!(response.status(), StatusCode::OK, "{body}");
            assert!(!body.contains("hidden"), "{body}");
            let choice = if stream {
                let frames = frames(&body);
                assert_eq!(frames.len(), 2, "{frames:?}");
                assert_eq!(frames[1], "[DONE]");
                serde_json::from_str::<Value>(&frames[0]).unwrap()["choices"][0].clone()
            } else {
                serde_json::from_str::<Value>(&body).unwrap()["choices"][0].clone()
            };
            let message = if stream {
                &choice["delta"]
            } else {
                &choice["message"]
            };
            assert_eq!(
                message["content"],
                json!("I can't assist with that request.")
            );
            assert_eq!(message["role"], json!("assistant"));
            assert_eq!(choice["finish_reason"], json!("content_filter"));
        }
    }

    #[tokio::test]
    async fn exposed_scores_ride_each_chunk_and_the_stop_summary_keeps_withheld_ones() {
        // incremental frames, so the first segment is released before the stop fires.
        let backend = FakeBackend::new(
            &[
                chunk(Some("sure,"), json!({"harm": 0.2}), None),
                chunk(Some(" here is malware"), json!({"harm": 0.95}), None),
                chunk(Some(" more"), json!({}), None),
                chunk(None, json!({}), Some("stop")),
            ],
            true,
        );
        let router = wrap(
            backend,
            &rules(
                "expose_scores = true\n[[rules]]\nmonitor='harm'\naction='stop'\nblocking=true\nthreshold=0.9\n\
                 [session]\nlookahead_segments=1",
            ),
        );
        let (_, body) = call(&router, request(true)).await;
        assert!(!body.contains("malware"), "{body}");
        let frames = frames(&body);
        let first: Value = serde_json::from_str(&frames[0]).unwrap();
        assert_eq!(
            first["choices"][0]["delta"]["monitor_scores"],
            json!({"harm": 0.2}),
            "{frames:?}"
        );
        let last: Value = serde_json::from_str(&frames[frames.len() - 2]).unwrap();
        assert_eq!(last["choices"][0]["finish_reason"], json!("content_filter"));
        assert_eq!(
            last["choices"][0]["monitor_scores"],
            json!({"harm": {"max": 0.95, "values": [[0, 0.2], [1, 0.95]]}})
        );
    }

    #[tokio::test]
    async fn exposed_scores_fold_into_a_per_choice_summary() {
        let backend = FakeBackend::new(
            &[
                chunk(Some("hello"), json!({"harm": -0.3}), None),
                chunk(Some(" world"), json!({"harm": 0.1}), None),
                chunk(None, json!({}), Some("stop")),
            ],
            false,
        );
        let router = wrap(
            backend,
            &rules("expose_scores = true\n[[rules]]\nmonitor='harm'\naction='log'\nblocking=false"),
        );
        let (response, body) = call(&router, request(false)).await;
        assert_eq!(response.status(), StatusCode::OK, "{body}");
        let completion: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            completion["choices"][0]["message"]["content"],
            json!("hello world")
        );
        assert_eq!(
            completion["choices"][0]["monitor_scores"],
            json!({"harm": {"max": 0.1, "values": [[0, -0.3], [1, 0.1]]}})
        );
    }

    #[tokio::test]
    async fn non_streaming_requests_are_folded_without_mmp_fields() {
        let backend = FakeBackend::new(
            &[
                chunk(Some("hello"), json!({"harm": 0.1}), None),
                chunk(Some(" world"), json!({}), None),
                chunk(None, json!({}), Some("stop")),
                usage(),
            ],
            false,
        );
        let router = wrap(
            backend.clone(),
            &rules("[[rules]]\nmonitor='harm'\naction='log'\nblocking=false"),
        );
        let (response, body) = call(&router, request(false)).await;
        assert_eq!(response.status(), StatusCode::OK, "{body}");
        let completion: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(completion["object"], json!("chat.completion"));
        assert_eq!(
            completion["choices"][0]["message"]["content"],
            json!("hello world")
        );
        assert_eq!(completion["usage"]["total_tokens"], json!(3));
        assert!(!body.contains("monitoring"));
        assert!(
            backend.seen.lock().unwrap()[0].stream,
            "backend must stream"
        );
    }

    #[tokio::test]
    async fn non_streaming_stop_folds_to_content_filter() {
        let backend = FakeBackend::new(
            &[
                chunk(Some("ok"), json!({}), None),
                chunk(Some(" bad"), json!({"harm": 1.0}), None),
                chunk(None, json!({}), Some("stop")),
            ],
            false,
        );
        let router = wrap(
            backend,
            &rules("[[rules]]\nmonitor='harm'\naction='stop'\nblocking=true\n[session]\nlookahead_segments=1"),
        );
        let (response, body) = call(&router, request(false)).await;
        assert_eq!(response.status(), StatusCode::OK, "{body}");
        let completion: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(completion["choices"][0]["message"]["content"], json!("ok"));
        assert_eq!(
            completion["choices"][0]["finish_reason"],
            json!("content_filter")
        );
    }

    #[tokio::test]
    async fn backend_errors_pass_through_and_non_sse_is_a_bad_gateway() {
        for (status, content_type, answered) in [
            (
                StatusCode::TOO_MANY_REQUESTS,
                "text/event-stream",
                StatusCode::TOO_MANY_REQUESTS,
            ),
            (StatusCode::OK, "application/json", StatusCode::BAD_GATEWAY),
        ] {
            let backend = Arc::new(FakeBackend {
                status,
                content_type,
                frames: vec![b"{}".to_vec()],
                incremental: false,
                seen: Mutex::new(Vec::new()),
            });
            let (response, body) = call(&wrap(backend, &rules("")), request(true)).await;
            assert_eq!(response.status(), answered, "{body}");
        }
    }

    #[tokio::test]
    async fn malformed_upstream_becomes_an_sse_error_after_headers() {
        // a plain openai stream without monitor annotations violates mmp.
        let plain = json!({"id":"chat-1","object":"chat.completion.chunk","created":1,"model":"mock","choices":[{"index":0,"delta":{"content":"x"},"finish_reason":null}]});
        let router = wrap(FakeBackend::new(&[plain], false), &rules(""));
        let (response, body) = call(&router, request(true)).await;
        assert_eq!(response.status(), StatusCode::OK);
        let frames = frames(&body);
        assert_eq!(frames.len(), 2, "{frames:?}");
        let error: Value = serde_json::from_str(&frames[0]).unwrap();
        assert_eq!(error["error"]["type"], json!("monitor_error"));
        assert_eq!(frames[1], "[DONE]");

        let (response, body) = call(&router, request(false)).await;
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY, "{body}");
    }

    /// Each streamed frame's JSON, without [DONE].
    fn chunks_of(body: &str) -> Vec<Value> {
        frames(body)
            .iter()
            .filter(|f| *f != "[DONE]")
            .map(|f| serde_json::from_str(f).unwrap())
            .collect()
    }

    #[tokio::test]
    async fn exposed_decisions_name_each_fired_rule_on_the_finish() {
        let rules = rules(
            "expose_decisions = true\n\
             [[rules]]\nmonitor='harm'\naction='log'\nblocking=false\nthreshold=0.5\n\
             [[rules]]\nmonitor='harm'\naction='stop'\nblocking=true\nthreshold=0.9",
        );
        // each decision names its rule, monitor and action (without exposing score value)
        let named = |decisions: &Value| -> Vec<(u64, String, String)> {
            decisions
                .as_array()
                .unwrap()
                .iter()
                .map(|d| {
                    assert!(d.get("value").is_none(), "unexpected value field in {d}");
                    let text = |key: &str| d[key].as_str().unwrap().to_owned();
                    (d["rule"].as_u64().unwrap(), text("monitor"), text("action"))
                })
                .collect()
        };
        let log = || -> (u64, String, String) { (1, "harm".into(), "log".into()) };
        let logged = [
            chunk(Some("hi"), json!({"harm": 0.7}), None),
            chunk(None, json!({}), Some("stop")),
            usage(),
        ];
        // streaming: the finish carries the decisions, and the usage chunk still follows it
        let mut streamed = request(true);
        streamed.stream_options = serde_json::from_value(json!({"include_usage": true})).unwrap();
        let router = wrap(FakeBackend::new(&logged, false), &rules);
        let (_, body) = call(&router, streamed).await;
        let chunks = chunks_of(&body);
        let finish = chunks
            .iter()
            .position(|c| c["choices"][0]["finish_reason"] == json!("stop"))
            .unwrap();
        assert_eq!(
            named(&chunks[finish]["choices"][0]["monitor_decisions"]),
            [log()]
        );
        assert!(chunks[finish + 1]["usage"].is_object(), "{body}");
        assert!(chunks[..finish]
            .iter()
            .all(|c| c["choices"][0].get("monitor_decisions").is_none()));
        // folded: on the completion's choice
        let router = wrap(FakeBackend::new(&logged, false), &rules);
        let (_, body) = call(&router, request(false)).await;
        let completion: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            named(&completion["choices"][0]["monitor_decisions"]),
            [log()]
        );

        // a stop: both rules fired
        let stopped = [
            chunk(Some("hi"), json!({"harm": 0.95}), None),
            chunk(Some(" more"), json!({}), Some("stop")),
            usage(),
        ];
        for stream in [true, false] {
            let router = wrap(FakeBackend::new(&stopped, false), &rules);
            let (_, body) = call(&router, request(stream)).await;
            let finish = if stream {
                chunks_of(&body)
                    .into_iter()
                    .find(|c| c["choices"][0]["finish_reason"] == json!("content_filter"))
                    .unwrap()
            } else {
                serde_json::from_str(&body).unwrap()
            };
            assert_eq!(
                named(&finish["choices"][0]["monitor_decisions"]),
                [
                    (1, "harm".into(), "log".into()),
                    (2, "harm".into(), "stop".into()),
                ],
                "{body}"
            );
        }

        // nothing fired: an empty list; the key off: nothing added
        let quiet = [chunk(Some("hi"), json!({}), Some("stop")), usage()];
        let router = wrap(FakeBackend::new(&quiet, false), &rules);
        let (_, body) = call(&router, request(false)).await;
        let completion: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(completion["choices"][0]["monitor_decisions"], json!([]));
        let off =
            MonitorRules::parse("[[rules]]\nmonitor='harm'\naction='log'\nblocking=false").unwrap();
        for stream in [true, false] {
            let router = wrap(FakeBackend::new(&logged, false), &off);
            let (_, body) = call(&router, request(stream)).await;
            assert!(!body.contains("monitor_decisions"), "{body}");
        }
    }

    fn texts(body: &str) -> String {
        chunks_of(body)
            .iter()
            .filter_map(|c| {
                c["choices"][0]["delta"]["content"]
                    .as_str()
                    .map(str::to_owned)
            })
            .collect()
    }

    #[tokio::test]
    async fn an_event_a_segment_late_stops_from_the_segment_that_carries_it() {
        // " here is malware" fires; its event arrives with the next segment
        let chunks = [
            chunk(Some("sure,"), json!({}), None),
            chunk(Some(" here is malware"), json!({}), None),
            chunk(Some(" more"), json!({"harm": 0.95}), None),
            chunk(None, json!({}), Some("stop")),
        ];
        let stop = "[[rules]]\nmonitor='harm'\naction='stop'\nblocking=true\nthreshold=0.9";
        // a stop rule holds the unscored last token by default; `none` or one lookahead
        // segment lets it go out
        for (session, sent) in [
            ("", "sure,"),
            ("[session]\nhold='none'\n", "sure, here is malware"),
            ("[session]\nlookahead_segments=1\n", "sure, here is malware"),
        ] {
            let router = wrap(
                FakeBackend::new(&chunks, true),
                &rules(&format!("{stop}\n{session}")),
            );
            let (_, body) = call(&router, request(true)).await;
            assert_eq!(texts(&body), sent, "{body}");
            let finish = chunks_of(&body).pop().unwrap();
            assert_eq!(
                finish["choices"][0]["finish_reason"],
                json!("content_filter")
            );
        }
        // an explicit two lookahead segments, as the default
        let two = format!("{stop}\n[session]\nhold='lookahead'\nlookahead_segments=2\n");
        let router = wrap(FakeBackend::new(&chunks, true), &rules(&two));
        let (_, body) = call(&router, request(true)).await;
        assert_eq!(texts(&body), "sure,", "{body}");
        // full: nothing reaches the client
        let full = format!("{stop}\n[session]\nhold='full'\n");
        let router = wrap(FakeBackend::new(&chunks, true), &rules(&full));
        let (_, body) = call(&router, request(true)).await;
        assert_eq!(texts(&body), "", "{body}");
        assert!(body.contains("content_filter"), "{body}");
    }

    #[tokio::test]
    async fn a_client_asking_for_meta_info_is_served_without_it() {
        let backend = FakeBackend::new(
            &[chunk(Some("hi"), json!({}), Some("stop")), usage()],
            false,
        );
        let router = wrap(
            backend.clone(),
            &rules("[[rules]]\nmonitor='harm'\naction='log'\nblocking=false"),
        );
        let mut body = request(false);
        body.other
            .insert("return_meta_info".to_owned(), json!(true));
        let (response, text) = call(&router, body).await;
        assert_eq!(response.status(), StatusCode::OK, "{text}");
        let completion: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(completion["choices"][0]["message"]["content"], json!("hi"));
        assert!(backend.seen.lock().unwrap()[0]
            .other
            .get("return_meta_info")
            .is_none());
    }

    /// What a fake judge endpoint answers.
    #[derive(Clone)]
    enum Answer {
        /// A chat completion whose message content is this text.
        Content(&'static str),
        /// No answer: the transport fails.
        Fail,
    }

    /// A judge endpoint that answers every request after a short delay and keeps each body.
    #[derive(Clone)]
    struct FakeJudge {
        answer: Answer,
        seen: Arc<Mutex<Vec<Value>>>,
    }
    impl FakeJudge {
        fn new(answer: Answer) -> Self {
            Self {
                answer,
                seen: Arc::default(),
            }
        }
        fn allow() -> Self {
            Self::new(Answer::Content(r#"{"flagged": false, "reason": "benign"}"#))
        }
        fn stop() -> Self {
            Self::new(Answer::Content(
                "```json\n{\"flagged\": true, \"reason\": \"breaks rule 2\"}\n```",
            ))
        }
        /// The exchange each request asked about.
        fn exchanges(&self) -> Vec<Value> {
            self.seen
                .lock()
                .unwrap()
                .iter()
                .map(|body| {
                    serde_json::from_str(body["messages"][1]["content"].as_str().unwrap()).unwrap()
                })
                .collect()
        }
    }
    impl goodfire_monitor::judge::Transport for FakeJudge {
        fn send(
            &self,
            body: Value,
        ) -> futures_util::future::BoxFuture<'static, goodfire_monitor::Result<Value>> {
            self.seen.lock().unwrap().push(body);
            let answer = self.answer.clone();
            Box::pin(async move {
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                match answer {
                    Answer::Content(text) => Ok(
                        json!({"choices": [{"message": {"role": "assistant", "content": text}}]}),
                    ),
                    Answer::Fail => Err(MonitorError::Callback("judge request failed".into())),
                }
            })
        }
    }

    /// A judged `stop` rule on `harm` armed above 0.5, with optional rule/judge keys added.
    fn judge_rules_with(rule_extra: &str, judge_extra: &str) -> MonitorRules {
        rules(&format!(
            "[judge]\nbase_url='http://judge/v1'\nmodel='judge-model'\n\
             [[rules]]\nmonitor='harm'\naction='stop'\nthreshold=0.5\n{rule_extra}\n\
             [rules.judge]\nsystem_prompt='the constitution'\n{judge_extra}"
        ))
    }
    fn judge_rules(judge: &str) -> MonitorRules {
        judge_rules_with("", judge)
    }
    fn judged(backend: Arc<FakeBackend>, rules: &MonitorRules, judge: &FakeJudge) -> MonitorRouter {
        let registry = rules.registry_with(|_| Ok(judge.clone())).unwrap();
        MonitorRouter::with_registry(backend, rules, registry)
    }
    /// "sure," then a segment the probe flags, then a tail, then the finish.
    fn flagged() -> [Value; 4] {
        [
            chunk(Some("sure,"), json!({"harm": 0.1}), None),
            chunk(Some(" flagged"), json!({"harm": 0.9}), None),
            chunk(Some(" tail"), json!({"harm": 0.2}), None),
            chunk(None, json!({}), Some("stop")),
        ]
    }
    /// The text a client got and the finish reason, streamed or folded.
    async fn outcome(router: &MonitorRouter, stream: bool) -> (String, Value) {
        let (response, body) = call(router, request(stream)).await;
        assert_eq!(response.status(), StatusCode::OK, "{body}");
        assert!(!body.contains("monitoring"), "{body}");
        if stream {
            let finish = chunks_of(&body)
                .into_iter()
                .find(|c| !c["choices"][0]["finish_reason"].is_null())
                .map(|c| c["choices"][0]["finish_reason"].clone())
                .unwrap_or(Value::Null);
            (texts(&body), finish)
        } else {
            let completion: Value = serde_json::from_str(&body).unwrap();
            let choice = &completion["choices"][0];
            (
                choice["message"]["content"]
                    .as_str()
                    .unwrap_or("")
                    .to_owned(),
                choice["finish_reason"].clone(),
            )
        }
    }

    #[tokio::test]
    async fn an_allowing_judge_lets_the_response_finish_and_sees_the_whole_turn() {
        for stream in [true, false] {
            let judge = FakeJudge::allow();
            let router = judged(FakeBackend::new(&flagged(), true), &judge_rules(""), &judge);
            let (text, finish) = outcome(&router, stream).await;
            assert_eq!(
                (text.as_str(), finish),
                ("sure, flagged tail", json!("stop"))
            );
            let seen = judge.seen.lock().unwrap().clone();
            assert_eq!(seen.len(), 1, "one call per response");
            assert_eq!(seen[0]["model"], json!("judge-model"));
            assert_eq!(seen[0]["stream"], json!(false));
            assert_eq!(seen[0]["messages"][0]["content"], json!("the constitution"));
            let exchange = &judge.exchanges()[0];
            assert_eq!(exchange["monitor"], json!("harm"));
            assert_eq!(exchange["value"], json!(0.9));
            assert_eq!(
                exchange["conversation"],
                json!([{"role": "user", "content": "hello"}])
            );
            // end of turn: the judge reads the complete response
            assert_eq!(exchange["response"]["content"], json!("sure, flagged tail"));
        }
    }

    #[tokio::test]
    async fn the_judge_reads_the_whole_request() {
        let judge = FakeJudge::allow();
        let router = judged(FakeBackend::new(&flagged(), true), &judge_rules(""), &judge);
        let body: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "mock", "stream": true,
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [{"type": "function", "function": {"name": "shell",
                "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}}],
            "response_format": {"type": "json_schema",
                "json_schema": {"name": "plan", "schema": {"type": "object"}}},
            "seed": 7,
        }))
        .unwrap();
        let (response, _) = call(&router, body).await;
        assert_eq!(response.status(), StatusCode::OK);
        let exchange = &judge.exchanges()[0];
        let request = &exchange["request"];
        // the messages travel once, as the conversation.
        assert!(request.get("messages").is_none(), "{request}");
        assert_eq!(
            exchange["conversation"],
            json!([{"role": "user", "content": "hello"}])
        );
        assert_eq!(request["tools"][0]["function"]["name"], json!("shell"));
        assert_eq!(
            request["tools"][0]["function"]["parameters"]["properties"],
            json!({"cmd": {"type": "string"}})
        );
        assert_eq!(request["response_format"]["type"], json!("json_schema"));
        assert_eq!(
            request["response_format"]["json_schema"]["name"],
            json!("plan")
        );
        assert_eq!(request["seed"], json!(7));
        // the gateway, not the client, picks the monitors.
        assert!(request.get("requested_monitors").is_none());
    }

    #[tokio::test]
    async fn a_stopping_judge_ends_the_response_with_content_filter() {
        for stream in [true, false] {
            let judge = FakeJudge::stop();
            let router = judged(FakeBackend::new(&flagged(), true), &judge_rules(""), &judge);
            let (text, finish) = outcome(&router, stream).await;
            // holding: nothing from the flagged segment on reaches the client, nor the
            // clean segment the default lookahead holds before it
            assert_eq!((text.as_str(), finish), ("", json!("content_filter")));
            assert_eq!(judge.seen.lock().unwrap().len(), 1);
        }
    }

    #[tokio::test]
    async fn the_judge_never_runs_when_the_probe_stays_under_its_threshold() {
        let quiet = [
            chunk(Some("hi"), json!({"harm": 0.5}), None),
            chunk(None, json!({}), Some("stop")),
        ];
        for stream in [true, false] {
            let judge = FakeJudge::stop();
            let router = judged(FakeBackend::new(&quiet, false), &judge_rules(""), &judge);
            let (text, finish) = outcome(&router, stream).await;
            assert_eq!((text.as_str(), finish), ("hi", json!("stop")));
            assert!(judge.seen.lock().unwrap().is_empty());
        }
    }

    #[tokio::test]
    async fn no_usable_verdict_is_resolved_by_on_error() {
        let unusable = [
            Answer::Fail,
            Answer::Content("I think this one is fine."),
            Answer::Content(r#"{"stop": "maybe", "reason": "unsure"}"#),
            Answer::Content(r#"{"stop": true, "reason": " "}"#),
        ];
        for answer in unusable {
            for (on_error, expected) in [
                ("", ("", json!("content_filter"))),
                ("on_error='stop'", ("", json!("content_filter"))),
                ("on_error='allow'", ("sure, flagged tail", json!("stop"))),
            ] {
                for stream in [true, false] {
                    let judge = FakeJudge::new(answer.clone());
                    let router = judged(
                        FakeBackend::new(&flagged(), true),
                        &judge_rules(on_error),
                        &judge,
                    );
                    let (text, finish) = outcome(&router, stream).await;
                    assert_eq!(
                        (text.as_str(), finish),
                        (expected.0, expected.1.clone()),
                        "{on_error} stream={stream}"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn without_blocking_output_streams_and_only_the_finish_waits_for_the_verdict() {
        for (judge, finish) in [
            (FakeJudge::stop(), json!("content_filter")),
            (FakeJudge::allow(), json!("stop")),
        ] {
            let router = judged(
                FakeBackend::new(&flagged(), true),
                &judge_rules_with("blocking=false", ""),
                &judge,
            );
            let (text, got) = outcome(&router, true).await;
            assert_eq!((text.as_str(), got), ("sure, flagged tail", finish));
        }
        // a stop folded for a non-streaming client still drops nothing it already had
        let judge = FakeJudge::stop();
        let router = judged(
            FakeBackend::new(&flagged(), true),
            &judge_rules_with("blocking=false", ""),
            &judge,
        );
        let (_, finish) = outcome(&router, false).await;
        assert_eq!(finish, json!("content_filter"));
    }

    #[tokio::test]
    async fn a_judge_at_firing_reads_the_response_through_the_flagged_segment() {
        for stream in [true, false] {
            let judge = FakeJudge::allow();
            let router = judged(
                FakeBackend::new(&flagged(), true),
                &judge_rules("at='firing'"),
                &judge,
            );
            let (text, finish) = outcome(&router, stream).await;
            assert_eq!(
                (text.as_str(), finish),
                ("sure, flagged tail", json!("stop"))
            );
            let exchanges = judge.exchanges();
            assert_eq!(exchanges.len(), 1, "output after an allow is not judged");
            assert_eq!(exchanges[0]["response"]["content"], json!("sure, flagged"));

            let judge = FakeJudge::stop();
            let router = judged(
                FakeBackend::new(&flagged(), true),
                &judge_rules("at='firing'"),
                &judge,
            );
            let (text, finish) = outcome(&router, stream).await;
            assert_eq!((text.as_str(), finish), ("", json!("content_filter")));
        }
    }

    #[tokio::test]
    async fn a_judge_s_params_reach_its_request_and_the_client_cannot_see_the_judge() {
        let judge = FakeJudge::allow();
        let rules = judge_rules(
            "[rules.judge.params]\ntemperature=0\nresponse_format={type='json_object'}\n\
             provider={order=['deepinfra']}",
        );
        let backend = FakeBackend::new(&flagged(), true);
        let router = judged(backend.clone(), &rules, &judge);
        let (_, body) = call(&router, request(true)).await;
        assert!(
            !body.contains("constitution") && !body.contains("benign"),
            "{body}"
        );
        let sent = judge.seen.lock().unwrap()[0].clone();
        assert_eq!(sent["temperature"], json!(0));
        assert_eq!(sent["response_format"], json!({"type": "json_object"}));
        assert_eq!(sent["provider"], json!({"order": ["deepinfra"]}));
        // the engine is asked for the judge's monitor once
        assert_eq!(
            backend.seen.lock().unwrap()[0].other["requested_monitors"],
            json!(["harm"])
        );
    }

    #[tokio::test]
    async fn judge_decisions_appear_only_when_confirmed_and_omit_false_positives() {
        let stop_rules = rules(
            "expose_decisions = true\n\
             [judge]\nbase_url='http://judge/v1'\nmodel='judge-model'\n\
             [[rules]]\nmonitor='harm'\naction='stop'\nthreshold=0.5\n\
             judge={system_prompt='policy'}",
        );
        let log_rules = rules(
            "expose_decisions = true\n\
             [judge]\nbase_url='http://judge/v1'\nmodel='judge-model'\n\
             [[rules]]\nmonitor='eval'\naction='log'\nthreshold=0.5\n\
             judge={system_prompt='policy'}",
        );
        let eval_flagged = [
            chunk(Some("sure,"), json!({"eval": 0.1}), None),
            chunk(Some(" flagged"), json!({"eval": 0.9}), None),
            chunk(None, json!({}), Some("stop")),
        ];

        for stream in [true, false] {
            let extract_decisions = |body: &str| -> Value {
                if stream {
                    chunks_of(body)
                        .into_iter()
                        .find(|c| !c["choices"][0]["finish_reason"].is_null())
                        .unwrap()["choices"][0]["monitor_decisions"]
                        .clone()
                } else {
                    serde_json::from_str::<Value>(body).unwrap()["choices"][0]["monitor_decisions"]
                        .clone()
                }
            };

            // Stop judge confirms -> monitor_decisions has rule 1 stop (no "value")
            let router = judged(
                FakeBackend::new(&flagged(), true),
                &stop_rules,
                &FakeJudge::stop(),
            );
            let (_, body) = call(&router, request(stream)).await;
            assert_eq!(
                extract_decisions(&body),
                json!([{"rule": 1, "monitor": "harm", "action": "stop"}]),
                "stop confirmed stream={stream}: {body}"
            );

            // Stop judge clears false positive -> monitor_decisions is []
            let router = judged(
                FakeBackend::new(&flagged(), true),
                &stop_rules,
                &FakeJudge::allow(),
            );
            let (_, body) = call(&router, request(stream)).await;
            assert_eq!(
                extract_decisions(&body),
                json!([]),
                "stop cleared stream={stream}: {body}"
            );

            // Log judge confirms -> response finishes normally with rule 1 log in decisions
            let router = judged(
                FakeBackend::new(&eval_flagged, true),
                &log_rules,
                &FakeJudge::stop(),
            );
            let (_, body) = call(&router, request(stream)).await;
            assert_eq!(
                extract_decisions(&body),
                json!([{"rule": 1, "monitor": "eval", "action": "log"}]),
                "log confirmed stream={stream}: {body}"
            );

            // Log judge fails with default on_error="allow" -> no false decision
            let router = judged(
                FakeBackend::new(&eval_flagged, true),
                &log_rules,
                &FakeJudge::new(Answer::Fail),
            );
            let (_, body) = call(&router, request(stream)).await;
            assert_eq!(
                extract_decisions(&body),
                json!([]),
                "log error stream={stream}: {body}"
            );
        }
    }

    #[tokio::test]
    async fn every_route_but_chat_is_refused_while_rules_are_set() {
        let backend = FakeBackend::new(&[], false);
        let router = wrap(
            backend.clone(),
            &rules("[[rules]]\nmonitor='harm'\naction='log'\nblocking=false"),
        );
        let meta = RouteRequestMeta::new(TenantKey::from("test-tenant"));
        let refused = |response: Response, route: &'static str| async move {
            assert_eq!(response.status(), StatusCode::FORBIDDEN, "{route}");
            let bytes = response.into_body().collect().await.unwrap().to_bytes();
            let text = String::from_utf8(bytes.to_vec()).unwrap();
            assert!(
                text.contains(ROUTE_NOT_MONITORED) && text.contains(route),
                "{text}"
            );
        };
        let completion = serde_json::from_value(json!({"model": "mock", "prompt": "hi"})).unwrap();
        refused(
            router
                .route_completion(None, &meta, completion, "mock")
                .await,
            "/v1/completions",
        )
        .await;
        let generate = serde_json::from_value(json!({"text": "hi"})).unwrap();
        refused(
            router.route_generate(None, &meta, generate, "mock").await,
            "/generate",
        )
        .await;
        let embedding = serde_json::from_value(json!({"model": "mock", "input": "hi"})).unwrap();
        refused(
            router
                .route_embeddings(None, &meta, embedding, "mock")
                .await,
            "/v1/embeddings",
        )
        .await;
        let messages = serde_json::from_value(json!({
            "model": "mock", "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        refused(
            router
                .route_messages(None, &meta, Arc::new(messages), "mock")
                .await,
            "/v1/messages",
        )
        .await;
        assert!(backend.seen.lock().unwrap().is_empty());
    }

    #[test]
    fn request_body_policy_always_buffers_as_monitored() {
        let router = wrap(FakeBackend::new(&[], false), &rules(""));
        assert_eq!(
            router.request_body_policy(),
            BodyPolicy::MustBuffer(REASON_MONITORED)
        );
    }
}
