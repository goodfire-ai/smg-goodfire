//! The judge transport: goodfire-monitor's `LLMJudge` builds the request and reads the
//! verdict, and this carries the request over smg's HTTP client.

use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use goodfire_monitor::{
    judge::{JudgeConfig, Transport},
    Error as MonitorError, Result as MonitorResult,
};
use serde_json::Value;
use smg_worker::connection::http_client::build_client;
use tracing::debug;

use crate::server::http_client_builder;

/// How much of an error body a failure message quotes.
const ERROR_BODY_CHARS: usize = 300;

/// Sends the judge's chat completions request to `base_url` with an optional bearer
/// token and the configured timeout. One attempt: a failure is the judge's `on_error`.
pub(super) struct HttpTransport {
    client: reqwest::Client,
    url: String,
    model: String,
    api_key: Option<String>,
    timeout_seconds: u64,
}

impl HttpTransport {
    pub(super) fn new(config: &JudgeConfig, api_key: Option<String>) -> Result<Self, String> {
        let url = config.url();
        let timeout = Duration::from_secs(config.timeout_seconds);
        let client = build_client(
            || http_client_builder().timeout(timeout),
            url.starts_with("https://"),
            "judge HTTP client",
        )?;
        Ok(Self {
            client,
            url,
            model: config.model.clone(),
            api_key,
            timeout_seconds: config.timeout_seconds,
        })
    }
}

impl Transport for HttpTransport {
    fn send(&self, body: Value) -> BoxFuture<'static, MonitorResult<Value>> {
        let mut request = self.client.post(&self.url).json(&body);
        if let Some(key) = &self.api_key {
            request = request.bearer_auth(key);
        }
        let url = self.url.clone();
        let model = self.model.clone();
        let timeout_seconds = self.timeout_seconds;
        Box::pin(async move {
            let started = Instant::now();
            let failed = |e: reqwest::Error| {
                if e.is_timeout() {
                    failure(format!("{url} timed out after {timeout_seconds}s"))
                } else {
                    failure(format!("{url} failed: {e}"))
                }
            };
            let response = request.send().await.map_err(failed)?;
            let status = response.status();
            let text = response.text().await.map_err(failed)?;
            debug!(
                %url,
                model,
                status = status.as_u16(),
                elapsed_ms = started.elapsed().as_millis() as u64,
                "judge endpoint answered"
            );
            if !status.is_success() {
                let quoted: String = text.chars().take(ERROR_BODY_CHARS).collect();
                return Err(failure(format!("{url} answered {status}: {quoted}")));
            }
            serde_json::from_str(&text)
                .map_err(|e| failure(format!("{url} answered with invalid json: {e}")))
        })
    }
}

fn failure(message: String) -> MonitorError {
    MonitorError::Callback(format!("judge request to {message}"))
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use axum::{
        http::{HeaderMap, StatusCode, Uri},
        Json,
    };
    use serde_json::json;

    use super::*;

    fn config(text: &str) -> JudgeConfig {
        let rules = goodfire_monitor::rules::MonitorRules::parse(&format!(
            "[[rules]]\nmonitor='harm'\naction='stop'\n[rules.judge]\n{text}"
        ))
        .unwrap();
        rules.rules[0].judge.clone().unwrap()
    }

    const BASE: &str = "model = 'm'\nsystem_prompt = 'judge this'\n";

    /// What a fake OpenAI-compatible server saw: path, authorization header, body.
    type Seen = Arc<Mutex<Vec<(String, Option<String>, Value)>>>;

    /// A local server that records each request and answers `status` with `answer`.
    async fn serve(status: StatusCode, answer: Value) -> (String, Seen) {
        let seen: Seen = Arc::default();
        let record = seen.clone();
        let app = axum::Router::new().fallback(
            move |uri: Uri, headers: HeaderMap, Json(body): Json<Value>| {
                let record = record.clone();
                let answer = answer.clone();
                async move {
                    let auth = headers
                        .get("authorization")
                        .map(|v| v.to_str().unwrap().to_owned());
                    record
                        .lock()
                        .unwrap()
                        .push((uri.path().to_owned(), auth, body));
                    (status, Json(answer))
                }
            },
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        #[expect(
            clippy::disallowed_methods,
            reason = "test server lives for the test process"
        )]
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (format!("http://{addr}"), seen)
    }

    #[tokio::test]
    async fn an_openrouter_judge_posts_the_body_with_its_bearer_key_and_params() {
        let completion = json!({"choices": [{"message": {"content": "{\"flagged\": false, \"reason\": \"ok\"}"}}]});
        let (root, seen) = serve(StatusCode::OK, completion.clone()).await;
        // the same table as an OpenRouter judge, with the local server as its host
        let config = config(&format!(
            "{BASE}base_url = '{root}/api/v1/'\napi_key_env = 'OPENROUTER_API_KEY'\n\
             [rules.judge.params]\ntemperature = 0\nresponse_format = {{ type = 'json_object' }}\n\
             provider = {{ order = ['deepinfra', 'together'], allow_fallbacks = false }}"
        ));
        let key =
            goodfire_monitor::rules::api_key(&config, |_| Some("test-key-not-real".to_owned()))
                .unwrap();
        let transport = HttpTransport::new(&config, key).unwrap();
        let body = json!({"model": "m", "temperature": 0, "stream": false,
            "provider": {"order": ["deepinfra", "together"], "allow_fallbacks": false},
            "response_format": {"type": "json_object"}, "messages": []});
        assert_eq!(transport.send(body.clone()).await.unwrap(), completion);
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        let (path, auth, sent) = &seen[0];
        assert_eq!(path, "/api/v1/chat/completions");
        assert_eq!(auth.as_deref(), Some("Bearer test-key-not-real"));
        assert_eq!(sent, &body);

        let openrouter = config_with_base("https://openrouter.ai/api/v1");
        assert_eq!(
            openrouter.url(),
            "https://openrouter.ai/api/v1/chat/completions"
        );
    }

    fn config_with_base(base: &str) -> JudgeConfig {
        config(&format!("{BASE}base_url = '{base}'"))
    }

    #[tokio::test]
    async fn a_judge_without_a_key_sends_no_authorization_and_errors_are_failures() {
        let (root, seen) = serve(StatusCode::OK, json!({"choices": []})).await;
        let transport = HttpTransport::new(&config_with_base(&format!("{root}/v1")), None).unwrap();
        transport.send(json!({})).await.unwrap();
        assert_eq!(seen.lock().unwrap()[0].1, None);

        let (root, _) = serve(StatusCode::TOO_MANY_REQUESTS, json!({"error": "slow down"})).await;
        let transport = HttpTransport::new(&config_with_base(&format!("{root}/v1")), None).unwrap();
        let error = transport.send(json!({})).await.unwrap_err().to_string();
        assert!(
            error.contains("429") && error.contains("slow down"),
            "{error}"
        );

        // nothing listens on this port
        let closed = portpicker::pick_unused_port().unwrap();
        let config = config_with_base(&format!("http://127.0.0.1:{closed}/v1"));
        let error = HttpTransport::new(&config, None)
            .unwrap()
            .send(json!({}))
            .await
            .unwrap_err();
        assert!(matches!(error, MonitorError::Callback(_)), "{error}");
    }
}
