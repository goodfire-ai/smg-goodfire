//! Confirmed rule decisions reported to clients when `expose_decisions = true`.

pub use goodfire_monitor::FiredDecision;
use serde_json::{json, Value};

/// Wire representation of one confirmed decision inside `monitor_decisions`.
pub fn client_decision(decision: &FiredDecision) -> Value {
    json!({
        "rule": decision.rule,
        "monitor": decision.monitor,
        "action": decision.action.as_str(),
    })
}

/// Wire array for `monitor_decisions` on a finished choice.
pub(super) fn client_decisions(decisions: &[FiredDecision]) -> Value {
    decisions.iter().map(client_decision).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::routers::monitor::rules::Action;

    #[test]
    fn client_decisions_serializes_rule_monitor_and_action_without_value() {
        let decisions = [
            FiredDecision {
                rule: 1,
                monitor: "example".into(),
                action: Action::Log,
            },
            FiredDecision {
                rule: 3,
                monitor: "harm".into(),
                action: Action::Stop,
            },
        ];
        assert_eq!(
            client_decisions(&decisions),
            json!([
                {"rule": 1, "monitor": "example", "action": "log"},
                {"rule": 3, "monitor": "harm", "action": "stop"},
            ])
        );
    }
}
