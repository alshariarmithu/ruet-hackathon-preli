"""Rule evaluation engine (Rule Language §1.2, §1.3, §1.4, §1.5)."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from .features import (
    KNOWN_COMPUTED_FACTS,
    HistoryStore,
    compute_facts_for_names,
    get_event_fact,
)
from .models import (
    CompiledRule,
    CompiledRuleset,
    DECISION_SEVERITY,
    EVENT_FIELD_KEYWORDS,
)


@dataclass(frozen=True)
class RuleEvalResult:
    decision: str
    reason_codes: list[str]
    matched_rules: list[str]
    should_freeze: bool
    facts: dict[str, Any]


def _json_type(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "bool"
    if isinstance(val, int):
        return "number"
    if isinstance(val, str):
        return "string"
    return "other"


def _nfc_lower(s: str) -> str:
    return unicodedata.normalize("NFC", s).lower()


def _collect_facts_from_condition(cond: dict[str, Any], out: list[str]) -> None:
    if "all" in cond:
        for child in cond["all"]:
            _collect_facts_from_condition(child, out)
    elif "any" in cond:
        for child in cond["any"]:
            _collect_facts_from_condition(child, out)
    elif "not" in cond:
        _collect_facts_from_condition(cond["not"], out)
    elif "fact" in cond:
        fact_name = cond["fact"]
        if fact_name in KNOWN_COMPUTED_FACTS and fact_name not in out:
            out.append(fact_name)


def extract_referenced_facts(ruleset: CompiledRuleset) -> list[str]:
    """Return every built-in fact and Keyword Table feature read by enabled rules."""
    out: list[str] = []
    for rule in ruleset.enabled_rules_sorted():
        _collect_facts_from_condition(rule.when, out)
    return out


def _resolve_fact(
    fact_name: str,
    payload: dict[str, Any],
    computed_facts: dict[str, Any],
) -> Any:
    if fact_name in EVENT_FIELD_KEYWORDS:
        return get_event_fact(payload, fact_name)
    if fact_name in computed_facts:
        return computed_facts[fact_name]
    # Anything not in the Keyword Table counts as missing (Rule Language §1.5, §1.6 #5).
    return None


def _eval_leaf(
    fact_name: str,
    op: str,
    expected: Any,
    payload: dict[str, Any],
    computed_facts: dict[str, Any],
) -> bool:
    fact_val = _resolve_fact(fact_name, payload, computed_facts)

    if op == "is_missing":
        return fact_val is None

    # Rule Language §1.4: for every operator except is_missing, missing/null -> false.
    if fact_val is None:
        return False

    fact_type = _json_type(fact_val)

    if op == "eq":
        return fact_type == _json_type(expected) and fact_val == expected

    if op == "neq":
        if fact_type != _json_type(expected):
            return False
        return fact_val != expected

    if op in ("gt", "gte", "lt", "lte"):
        if fact_type != "number" or _json_type(expected) != "number":
            return False
        if op == "gt":
            return fact_val > expected
        if op == "gte":
            return fact_val >= expected
        if op == "lt":
            return fact_val < expected
        return fact_val <= expected

    if op == "in":
        if not isinstance(expected, list):
            return False
        return any(
            _json_type(elem) == fact_type and elem == fact_val for elem in expected
        )

    if op == "not_in":
        if not isinstance(expected, list):
            return False
        return not any(
            _json_type(elem) == fact_type and elem == fact_val for elem in expected
        )

    if op == "contains_any":
        if fact_type != "string" or not isinstance(expected, list):
            return False
        norm_fact = _nfc_lower(fact_val)
        for elem in expected:
            if isinstance(elem, str) and _nfc_lower(elem) in norm_fact:
                return True
        return False

    return False


def evaluate_condition(
    cond: dict[str, Any],
    payload: dict[str, Any],
    computed_facts: dict[str, Any],
) -> bool:
    """Recursively evaluate a compiled condition AST. Always returns a strict bool."""
    if "all" in cond:
        return all(
            evaluate_condition(child, payload, computed_facts) for child in cond["all"]
        )
    if "any" in cond:
        return any(
            evaluate_condition(child, payload, computed_facts) for child in cond["any"]
        )
    if "not" in cond:
        return not evaluate_condition(cond["not"], payload, computed_facts)
    if "fact" in cond and "op" in cond:
        return _eval_leaf(
            cond["fact"],
            cond["op"],
            cond.get("value"),
            payload,
            computed_facts,
        )
    return False


def evaluate_ruleset(
    ruleset: CompiledRuleset,
    payload: dict[str, Any],
    ts_dhaka: datetime,
    available_balance: int,
    history: HistoryStore,
    confirmed_fraud_payees: set[str],
) -> RuleEvalResult:
    """Compute all facts referenced by enabled rules and evaluate the live ruleset."""
    referenced = extract_referenced_facts(ruleset)
    computed_facts = compute_facts_for_names(
        referenced,
        payload,
        ts_dhaka,
        available_balance,
        history,
        confirmed_fraud_payees,
    )

    matched: list[CompiledRule] = []
    for rule in ruleset.enabled_rules_sorted():
        if evaluate_condition(rule.when, payload, computed_facts):
            matched.append(rule)
            if rule.stop:
                break

    if not matched:
        return RuleEvalResult(
            decision=ruleset.default_decision,
            reason_codes=[ruleset.default_reason],
            matched_rules=[],
            should_freeze=False,
            facts=computed_facts,
        )

    final_decision = max(
        (r.then.decision for r in matched),
        key=lambda d: DECISION_SEVERITY[d],
    )

    reason_codes: list[str] = []
    for r in matched:
        if (
            r.then.decision == final_decision
            and r.then.reason != "NONE"
            and r.then.reason not in reason_codes
        ):
            reason_codes.append(r.then.reason)
    if not reason_codes:
        reason_codes = ["NONE"]

    should_freeze = final_decision == "DECLINE" and any(
        r.then.decision == "DECLINE" and r.then.freeze for r in matched
    )

    return RuleEvalResult(
        decision=final_decision,
        reason_codes=reason_codes,
        matched_rules=[r.id for r in matched],
        should_freeze=should_freeze,
        facts=computed_facts,
    )
