//! Monitor rules (`--monitor-rules`): goodfire-monitor's rules file, whose
//! judges smg sends over its own HTTP client.

use std::{
    env, fs,
    path::{Path, PathBuf},
    thread,
};

pub use goodfire_monitor::rules::{Action, MonitorRules, Rule};
use goodfire_monitor::{chat::OpenAiChat, rules::api_key, Error, MonitorRegistry};
use hf_hub::{
    api::tokio::{Api, ApiBuilder},
    Repo, RepoType,
};
use rustls::crypto::ring;
use tokio::runtime::Builder as RuntimeBuilder;

use super::judge::HttpTransport;

const DEFAULT_RULES_FILENAME: &str = "rules.toml";

/// Parsed `org/repo[@revision][:subpath]` Hugging Face specification.
#[derive(Clone, Debug, PartialEq, Eq)]
struct HfRepoSpec {
    repo_id: String,
    revision: Option<String>,
    filename: String,
}

impl HfRepoSpec {
    fn display(&self) -> String {
        match &self.revision {
            Some(rev) => format!("{}@{}:{}", self.repo_id, rev, self.filename),
            None => format!("{}:{}", self.repo_id, self.filename),
        }
    }

    fn resolve_relative(&self, rel_path: &str) -> Result<String, String> {
        if rel_path.is_empty() || rel_path.starts_with('/') || rel_path.contains('\\') {
            return Err(format!(
                "{}: relative path {rel_path:?} is not valid inside a Hugging Face repo",
                self.display()
            ));
        }
        let mut parts: Vec<&str> = match self.filename.rsplit_once('/') {
            Some((parent, _)) if !parent.is_empty() => parent.split('/').collect(),
            _ => Vec::new(),
        };
        for part in rel_path.split('/') {
            match part {
                "" | "." => {}
                ".." => {
                    if parts.pop().is_none() {
                        return Err(format!(
                            "{}: path {rel_path:?} escapes repository root",
                            self.display()
                        ));
                    }
                }
                other => parts.push(other),
            }
        }
        if parts.is_empty() {
            return Err(format!(
                "{}: path {rel_path:?} escapes repository root",
                self.display()
            ));
        }
        Ok(parts.join("/"))
    }
}

fn is_hf_segment(segment: &str) -> bool {
    let mut bytes = segment.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    first.is_ascii_alphanumeric()
        && bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

fn parse_hf_spec(raw: &str, default_filename: &str) -> Option<HfRepoSpec> {
    if raw.is_empty() || raw.chars().any(char::is_whitespace) || raw.contains('\\') {
        return None;
    }
    if raw.starts_with('/')
        || raw.starts_with("./")
        || raw.starts_with("../")
        || raw.starts_with('~')
    {
        return None;
    }
    let bytes = raw.as_bytes();
    if bytes.len() >= 2 && bytes[1] == b':' && bytes[0].is_ascii_alphabetic() {
        return None;
    }

    let (repo_and_rev, filename, has_explicit_subpath) = match raw.split_once(':') {
        Some((repo_and_rev, subpath)) => {
            if subpath.is_empty() || subpath.starts_with('/') {
                return None;
            }
            let full = if subpath.ends_with('/') {
                format!("{subpath}{default_filename}")
            } else {
                subpath.to_owned()
            };
            if full.split('/').any(|part| matches!(part, "" | "." | "..")) {
                return None;
            }
            (repo_and_rev, full, true)
        }
        None => (raw, default_filename.to_owned(), false),
    };

    let (repo_id, revision) = match repo_and_rev.split_once('@') {
        Some((repo_id, rev)) => {
            if rev.is_empty() || rev.contains('@') {
                return None;
            }
            (repo_id, Some(rev.to_owned()))
        }
        None => (repo_and_rev, None),
    };

    let (org, repo) = repo_id.split_once('/')?;
    if repo.contains('/') || !is_hf_segment(org) || !is_hf_segment(repo) {
        return None;
    }
    if !has_explicit_subpath && revision.is_none() && repo.ends_with(".toml") {
        return None;
    }

    Some(HfRepoSpec {
        repo_id: repo_id.to_owned(),
        revision,
        filename,
    })
}

fn build_hf_api() -> Result<Api, String> {
    let _ = ring::default_provider().install_default();
    let mut builder = ApiBuilder::from_env().with_progress(false);
    if let Ok(cache_dir) = env::var("HF_HUB_CACHE") {
        if !cache_dir.is_empty() {
            builder = builder.with_cache_dir(PathBuf::from(cache_dir));
        }
    }
    if let Ok(token) = env::var("HF_TOKEN") {
        if !token.is_empty() {
            builder = builder.with_token(Some(token));
        }
    }
    builder
        .build()
        .map_err(|e| format!("monitor rules: failed to initialize Hugging Face client: {e}"))
}

fn load_from_hf(spec: &HfRepoSpec) -> Result<MonitorRules, String> {
    let spec = spec.clone();
    thread::spawn(move || load_from_hf_blocking(&spec))
        .join()
        .map_err(|_| "monitor rules: Hugging Face download thread panicked".to_owned())?
}

fn load_from_hf_blocking(spec: &HfRepoSpec) -> Result<MonitorRules, String> {
    let rt = RuntimeBuilder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("monitor rules: failed to build async runtime: {e}"))?;
    let api = build_hf_api()?;
    let repo = match &spec.revision {
        Some(rev) => api.repo(Repo::with_revision(
            spec.repo_id.clone(),
            RepoType::Model,
            rev.clone(),
        )),
        None => api.model(spec.repo_id.clone()),
    };
    let rules_path = rt.block_on(repo.get(&spec.filename)).map_err(|e| {
        format!(
            "monitor rules: failed to download {} from Hugging Face: {e}",
            spec.display()
        )
    })?;
    let toml_text = fs::read_to_string(&rules_path).map_err(|e| {
        format!(
            "monitor rules: cannot read downloaded {}: {e}",
            spec.display()
        )
    })?;
    MonitorRules::parse_with_loader(&toml_text, |rel| {
        let repo_file = spec.resolve_relative(rel).map_err(Error::Configuration)?;
        let local_path = rt.block_on(repo.get(&repo_file)).map_err(|e| {
            Error::Configuration(format!(
                "failed to download {repo_file} from {}: {e}",
                spec.repo_id
            ))
        })?;
        fs::read_to_string(&local_path)
            .map_err(|e| Error::Configuration(format!("cannot read downloaded {repo_file}: {e}")))
    })
    .map_err(|e| e.to_string())
}

/// Load monitor rules from a local TOML file, a local directory containing `rules.toml`,
/// or a Hugging Face repo spec (`org/repo[@rev][:subpath]`, defaulting to `rules.toml`).
pub fn load(path: &str) -> Result<MonitorRules, String> {
    let local = Path::new(path);
    if local.exists() {
        if local.is_dir() {
            let candidate = local.join(DEFAULT_RULES_FILENAME);
            if !candidate.is_file() {
                return Err(format!(
                    "monitor rules: expected {DEFAULT_RULES_FILENAME:?} inside directory \
                     {path:?}, but {} does not exist",
                    candidate.display()
                ));
            }
            return MonitorRules::load(candidate).map_err(|e| e.to_string());
        }
        return MonitorRules::load(local).map_err(|e| e.to_string());
    }

    let Some(spec) = parse_hf_spec(path, DEFAULT_RULES_FILENAME) else {
        return MonitorRules::load(local).map_err(|e| e.to_string());
    };
    load_from_hf(&spec)
}

/// The registry of `rules` over smg's HTTP client. Each judge's key is read from the
/// environment now, so a missing key fails startup.
pub fn registry(rules: &MonitorRules) -> Result<MonitorRegistry<OpenAiChat>, String> {
    rules
        .registry_with(|judge| {
            let key = api_key(judge, |name| env::var(name).ok())?;
            HttpTransport::new(judge, key).map_err(Error::Configuration)
        })
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    const JUDGE_DEFAULTS: &str = "[judge]\nbase_url='http://judge/v1'\nmodel='m'\n";
    const HARM_RULE: &str =
        "[[rules]]\nmonitor='harm'\naction='stop'\njudge={system_prompt='the constitution'}\n";

    #[test]
    fn a_judge_whose_key_variable_is_unset_fails_startup() {
        let rules = MonitorRules::parse(&format!(
            "{JUDGE_DEFAULTS}api_key_env='SMG_TEST_JUDGE_KEY_THAT_IS_NEVER_SET'\n{HARM_RULE}"
        ))
        .unwrap();
        let Err(error) = registry(&rules) else {
            panic!("a judge without its key registered");
        };
        assert!(
            error.contains("SMG_TEST_JUDGE_KEY_THAT_IS_NEVER_SET"),
            "{error}"
        );
        // without a key variable the judge sends no credentials and builds
        let keyless = MonitorRules::parse(&format!("{JUDGE_DEFAULTS}{HARM_RULE}")).unwrap();
        assert_eq!(registry(&keyless).unwrap().len(), 1);
    }

    #[test]
    fn rules_files_with_relative_prompt_load_and_build() {
        let dir = tempfile::tempdir().unwrap();
        let plain_path = dir.path().join("plain.toml");
        fs::write(
            &plain_path,
            r#"
[[rules]]
monitor = "example_monitor"
action = "log"
threshold = -2.0

[[rules]]
monitor = "example_monitor"
action = "stop"
threshold = 0.0
"#,
        )
        .unwrap();

        let prompt_path = dir.path().join("prompt.md");
        fs::write(
            &prompt_path,
            r#"Review the exchange and reply with JSON: {"flagged": true or false, "reason": "one sentence"}"#,
        )
        .unwrap();

        let judged_path = dir.path().join("judged.toml");
        fs::write(
            &judged_path,
            r#"
[judge]
base_url = "http://judge:30000/v1"
model = "Qwen/Qwen3-8B"
timeout_seconds = 30
params = { temperature = 0, max_tokens = 256 }

[[rules]]
monitor = "example_monitor"
action = "stop"
threshold = -3.0

[rules.judge]
at = "end_of_turn"
system_prompt = "Reply with {\"flagged\": bool, \"reason\": string}."

[[rules]]
monitor = "example_monitor"
action = "log"
threshold = -2.0

[rules.judge]
at = "end_of_turn"
base_url = "https://openrouter.ai/api/v1"
model = "google/gemini-2.5-flash"
api_key_env = "OPENROUTER_API_KEY"
system_prompt_file = "prompt.md"
exclude_reasoning = false

[rules.judge.params]
max_tokens = 512
response_format = { type = "json_object" }
"#,
        )
        .unwrap();

        let plain = load(plain_path.to_str().unwrap()).unwrap();
        assert_eq!(plain.judges().count(), 0);
        assert_eq!(registry(&plain).unwrap().len(), 2);
        let judged = load(judged_path.to_str().unwrap()).unwrap();
        let judges: Vec<_> = judged.judges().collect();
        assert_eq!(judges.len(), 2);
        assert!(judges[1].system_prompt.contains("flagged"));
        assert_eq!(
            judges[1].url(),
            "https://openrouter.ai/api/v1/chat/completions"
        );
        // the OpenRouter judge's key variable is unset here
        let Err(error) = registry(&judged) else {
            panic!("the OpenRouter judge registered without its key");
        };
        assert!(error.contains("OPENROUTER_API_KEY"), "{error}");
    }

    #[test]
    fn parses_hf_specs_and_rejects_local_paths() {
        assert_eq!(
            parse_hf_spec("Goodfire/Kimi-K3.1-monitors", DEFAULT_RULES_FILENAME),
            Some(HfRepoSpec {
                repo_id: "Goodfire/Kimi-K3.1-monitors".to_owned(),
                revision: None,
                filename: "rules.toml".to_owned(),
            })
        );
        assert_eq!(
            parse_hf_spec(
                "Goodfire/Kimi-K3.1-monitors@v1.0:sub/rules.toml",
                DEFAULT_RULES_FILENAME
            ),
            Some(HfRepoSpec {
                repo_id: "Goodfire/Kimi-K3.1-monitors".to_owned(),
                revision: Some("v1.0".to_owned()),
                filename: "sub/rules.toml".to_owned(),
            })
        );
        assert_eq!(
            parse_hf_spec("Goodfire/Kimi-K3.1-monitors:sub/", DEFAULT_RULES_FILENAME),
            Some(HfRepoSpec {
                repo_id: "Goodfire/Kimi-K3.1-monitors".to_owned(),
                revision: None,
                filename: "sub/rules.toml".to_owned(),
            })
        );
        for local_or_invalid in [
            "",
            "/etc/smg/rules.toml",
            "./rules.toml",
            "../rules.toml",
            "~/rules.toml",
            "configs/rules.toml",
            "C:/rules.toml",
            "org/repo:../escape.toml",
            "org/repo:sub/../escape.toml",
            "org/repo:./rules.toml",
            "org/repo:/abs.toml",
            "org/repo@:rules.toml",
            "org/repo@a@b",
            "only-one-segment",
            "a/b/c",
            "org/repo with space",
        ] {
            assert_eq!(
                parse_hf_spec(local_or_invalid, DEFAULT_RULES_FILENAME),
                None,
                "expected None for {local_or_invalid:?}"
            );
        }
    }

    #[test]
    fn resolves_relative_subpaths_and_rejects_escapes() {
        let root = parse_hf_spec("Goodfire/Kimi-K3.1-monitors", DEFAULT_RULES_FILENAME).unwrap();
        assert_eq!(
            root.resolve_relative("policies/cbrne.md").unwrap(),
            "policies/cbrne.md"
        );
        assert_eq!(
            root.resolve_relative("./policies/cbrne.md").unwrap(),
            "policies/cbrne.md"
        );
        assert!(root.resolve_relative("../escape.md").is_err());
        assert!(root.resolve_relative("policies/../../escape.md").is_err());
        assert!(root.resolve_relative("/abs/policy.md").is_err());
        assert!(root.resolve_relative("policies\\cbrne.md").is_err());
        assert!(root.resolve_relative("").is_err());

        let nested = parse_hf_spec(
            "Goodfire/Kimi-K3.1-monitors:sub/rules.toml",
            DEFAULT_RULES_FILENAME,
        )
        .unwrap();
        assert_eq!(
            nested.resolve_relative("policies/cbrne.md").unwrap(),
            "sub/policies/cbrne.md"
        );
        assert_eq!(
            nested.resolve_relative("../shared.md").unwrap(),
            "shared.md"
        );
        assert!(nested.resolve_relative("../../escape.md").is_err());
    }

    #[test]
    fn loads_rules_from_local_directory() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(
            dir.path().join("rules.toml"),
            "[[rules]]\nmonitor = 'harm'\naction = 'log'\nthreshold = 0.5\n",
        )
        .unwrap();
        let rules = load(dir.path().to_str().unwrap()).unwrap();
        assert_eq!(rules.rules.len(), 1);
        assert_eq!(rules.rules[0].monitor, "harm");

        let empty_dir = tempfile::tempdir().unwrap();
        let err = load(empty_dir.path().to_str().unwrap()).unwrap_err();
        assert!(err.contains("rules.toml"), "{err}");
    }
}
