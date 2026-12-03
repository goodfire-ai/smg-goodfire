//! Monitored chat completions: [`MonitorRouter`] applies monitor rules and LLM judges
//! to chat streams through goodfire-monitor.

pub mod decisions;
mod fold;
mod judge;
mod router;
pub mod rules;

use std::sync::Arc;

pub use router::MonitorRouter;
pub use rules::MonitorRules;
use tracing::info;

use crate::{config::RouterConfig, routers::RouterTrait};

/// `router` wrapped in a [`MonitorRouter`] when `config` names monitor rules.
pub fn wrap(
    router: Arc<dyn RouterTrait>,
    config: &RouterConfig,
) -> Result<Arc<dyn RouterTrait>, String> {
    let Some(path) = &config.monitor_rules_path else {
        return Ok(router);
    };
    let rules = rules::load(path)?;
    let monitored = MonitorRouter::from_rules(router, &rules)?;
    info!(
        path,
        rules = rules.rules.len(),
        judges = rules.judges().count(),
        monitors = ?monitored.monitors(),
        "Monitoring chat completions"
    );
    for judge in rules.judges() {
        info!(
            monitor = judge.monitor,
            action = ?judge.action,
            threshold = ?judge.threshold,
            at = ?judge.at,
            blocking = judge.blocking,
            url = judge.url(),
            model = judge.model,
            on_error = ?judge.on_error,
            "LLM judge"
        );
    }
    Ok(Arc::new(monitored))
}
