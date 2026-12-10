"""Tests for strict typing, operators, NFC contains_any, priority, stop & aggregation."""

from __future__ import annotations

from datetime import datetime

from night_watch.features import HistoryStore
from night_watch.models import CompiledRule, CompiledRuleset, DHAKA_TZ, RuleOutcome
from night_watch.rule_engine import evaluate_condition, evaluate_ruleset
from tests.helpers import make_transfer


def _dt(s: str) -> datetime:
    return datetime.fromisoformat(s).astimezone(DHAKA_TZ)


def test_strict_typing_and_missing_facts() -> None:
    ev = make_transfer("S-1", 2, "2026-12-10T22:10:00+06:00", amount=7000, memo="Café টাকা")
    facts = {"counterparty.is_new": True, "f.mins_since_sim_swap": None}

    # Bool != int (Rule Language §1.4 example)
    assert evaluate_condition(
        {"fact": "counterparty.is_new", "op": "eq", "value": 1}, ev, facts
    ) is False
    # neq on mismatched type is ALSO false!
    assert evaluate_condition(
        {"fact": "counterparty.is_new", "op": "neq", "value": 1}, ev, facts
    ) is False
    # neq on missing fact is false; surrounding `not` turns it into true!
    assert evaluate_condition(
        {"fact": "f.mins_since_sim_swap", "op": "neq", "value": 10}, ev, facts
    ) is False
    assert evaluate_condition(
        {"not": {"fact": "f.mins_since_sim_swap", "op": "neq", "value": 10}}, ev, facts
    ) is True
    # is_missing on missing/null/unknown fact is true
    assert evaluate_condition(
        {"fact": "f.mins_since_sim_swap", "op": "is_missing", "value": None}, ev, facts
    ) is True
    assert evaluate_condition(
        {"fact": "f.unknown_risk_score", "op": "is_missing", "value": None}, ev, facts
    ) is True
    assert evaluate_condition(
        {"fact": "f.unknown_risk_score", "op": "gt", "value": 0}, ev, facts
    ) is False

    # String vs int
    assert evaluate_condition(
        {"fact": "event.amount", "op": "eq", "value": "7000"}, ev, facts
    ) is False

    # in / not_in with empty list, mixed types, and missing fact
    assert evaluate_condition(
        {"fact": "event.rail", "op": "in", "value": []}, ev, facts
    ) is False
    assert evaluate_condition(
        {"fact": "event.rail", "op": "not_in", "value": []}, ev, facts
    ) is True
    assert evaluate_condition(
        {"fact": "f.mins_since_sim_swap", "op": "not_in", "value": []}, ev, facts
    ) is False
    assert evaluate_condition(
        {"fact": "counterparty.is_new", "op": "in", "value": [1, "true"]}, ev, facts
    ) is False

    # contains_any: Unicode NFD vs NFC normalization + case-insensitivity + empty string
    decomposed_cafe = "CAFE\u0301"
    assert evaluate_condition(
        {"fact": "event.memo", "op": "contains_any", "value": [decomposed_cafe]},
        ev,
        facts,
    ) is True
    assert evaluate_condition(
        {"fact": "event.memo", "op": "contains_any", "value": ["টাকা"]}, ev, facts
    ) is True
    assert evaluate_condition(
        {"fact": "event.memo", "op": "contains_any", "value": [""]}, ev, facts
    ) is True
    assert evaluate_condition(
        {"fact": "event.memo", "op": "contains_any", "value": []}, ev, facts
    ) is False
    assert evaluate_condition(
        {"fact": "event.amount", "op": "contains_any", "value": ["7"]}, ev, facts
    ) is False

    # Empty all / empty any
    assert evaluate_condition({"all": []}, ev, facts) is True
    assert evaluate_condition({"any": []}, ev, facts) is False


def test_priority_tiebreak_disabled_facts_stop_and_aggregation() -> None:
    # Two rules with same priority=10 -> tie-break by id ascending ("R-A" before "R-B")
    # Disabled rule reads f.out_count_30m -> MUST NOT appear in facts!
    # R-A matches (HOLD, ACCOUNT_TAKEOVER, stop=False)
    # R-B matches (DECLINE, MULE_ACTIVITY, freeze=True, stop=True)
    # R-C priority=20 would match, but R-B has stop=True -> NOT evaluated;
    # HOWEVER R-C is an enabled rule in the live ruleset so its fact (f.failed_logins_60m) IS in facts!
    ruleset = CompiledRuleset(
        version="R-TEST",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=(
            CompiledRule(
                id="R-B",
                priority=10,
                enabled=True,
                when={"fact": "counterparty.is_new", "op": "eq", "value": True},
                then=RuleOutcome("DECLINE", "MULE_ACTIVITY", freeze=True),
                stop=True,
            ),
            CompiledRule(
                id="R-A",
                priority=10,
                enabled=True,
                when={"fact": "event.amount", "op": "gte", "value": 1000},
                then=RuleOutcome("HOLD", "ACCOUNT_TAKEOVER", freeze=False),
                stop=False,
            ),
            CompiledRule(
                id="R-DISABLED",
                priority=5,
                enabled=False,
                when={"fact": "f.out_count_30m", "op": "gte", "value": 0},
                then=RuleOutcome("DECLINE", "CARD_TESTING", freeze=True),
                stop=True,
            ),
            CompiledRule(
                id="R-C",
                priority=20,
                enabled=True,
                when={"fact": "f.failed_logins_60m", "op": "gte", "value": 0},
                then=RuleOutcome("HOLD", "DORMANT_REACTIVATION", freeze=False),
                stop=False,
            ),
        ),
    )

    ev = make_transfer("S-1", 2, "2026-12-10T22:10:00+06:00", amount=5000, first_seen=None)
    res = evaluate_ruleset(
        ruleset,
        ev,
        _dt(ev["ts"]),
        available_balance=50000,
        history=HistoryStore(),
        confirmed_fraud_payees=set(),
    )

    assert res.decision == "DECLINE"
    assert res.matched_rules == ["R-A", "R-B"]
    assert res.reason_codes == ["ACCOUNT_TAKEOVER", "MULE_ACTIVITY"]
    assert res.should_freeze is True
    assert "f.out_count_30m" not in res.facts
    assert "event.amount" not in res.facts
    assert res.facts == {
        "counterparty.is_new": True,
        "f.failed_logins_60m": 0,
    }
