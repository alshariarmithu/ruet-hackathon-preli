"""Adversarial stress tests for night_watch.rule_engine, models, and feature resolution."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import pytest

from night_watch.features import HistoryStore
from night_watch.models import (
    CompiledRule,
    CompiledRuleset,
    DHAKA_TZ,
    HistoryEvent,
    RuleOutcome,
)
from night_watch.rule_engine import (
    evaluate_condition,
    evaluate_ruleset,
    extract_referenced_facts,
)
from tests.helpers import make_customer, make_transfer


TS_BASE = datetime(2026, 12, 10, 23, 15, 0, tzinfo=DHAKA_TZ)
TS_BASE_ISO = "2026-12-10T23:15:00+06:00"


def _rule(
    rule_id: str,
    when: dict[str, Any],
    *,
    priority: int = 10,
    enabled: bool = True,
    decision: str = "HOLD",
    reason: str = "MULE_ACTIVITY",
    freeze: bool = False,
    stop: bool = False,
) -> CompiledRule:
    return CompiledRule(
        id=rule_id,
        priority=priority,
        enabled=enabled,
        when=when,
        then=RuleOutcome(decision=decision, reason=reason, freeze=freeze),
        stop=stop,
    )


def _ruleset(
    *rules: CompiledRule,
    default_decision: str = "APPROVE",
    default_reason: str = "NONE",
    version: str = "STRESS-1",
) -> CompiledRuleset:
    return CompiledRuleset(
        version=version,
        default_decision=default_decision,
        default_reason=default_reason,
        rules=tuple(rules),
    )


def _eval_single(
    when: dict[str, Any],
    payload: dict[str, Any],
    *,
    computed_facts: dict[str, Any] | None = None,
) -> bool:
    return evaluate_condition(when, payload, computed_facts or {})


def _eval_rules(
    ruleset: CompiledRuleset,
    payload: dict[str, Any],
    *,
    ts_dhaka: datetime = TS_BASE,
    available_balance: int = 100_000,
    history: HistoryStore | None = None,
    confirmed_fraud_payees: set[str] | None = None,
):
    return evaluate_ruleset(
        ruleset=ruleset,
        payload=payload,
        ts_dhaka=ts_dhaka,
        available_balance=available_balance,
        history=history or HistoryStore(),
        confirmed_fraud_payees=confirmed_fraud_payees or set(),
    )


# ---------------------------------------------------------------------------
# 1. Deeply nested boolean ASTs, De Morgan, double negation, empty all/any
# ---------------------------------------------------------------------------


def test_empty_all_evaluates_true() -> None:
    payload = make_transfer("S-AST-1", 2, TS_BASE_ISO)
    assert _eval_single({"all": []}, payload) is True


def test_empty_any_evaluates_false() -> None:
    payload = make_transfer("S-AST-2", 2, TS_BASE_ISO)
    assert _eval_single({"any": []}, payload) is False


def test_nested_empty_combinators_with_not() -> None:
    payload = make_transfer("S-AST-3", 2, TS_BASE_ISO)
    assert _eval_single(
        {"all": [{"any": []}, {"not": {"all": []}}]},
        payload,
    ) is False
    assert _eval_single(
        {"any": [{"all": []}, {"not": {"any": []}}]},
        payload,
    ) is True
    assert _eval_single(
        {"all": [{"not": {"any": []}}, {"any": [{"all": []}]}]},
        payload,
    ) is True


@pytest.mark.parametrize(
    ("amount", "memo", "expected"),
    [
        pytest.param(50000, "urgent cashout", True, id="5_level_true_branch"),
        pytest.param(500, "salary", False, id="5_level_false_branch"),
    ],
)
def test_five_level_deep_ast_all_any_not(
    amount: int, memo: str, expected: bool
) -> None:
    payload = make_transfer("S-AST-5L", 2, TS_BASE_ISO, amount=amount, memo=memo)
    # Level 1 (all) -> Level 2 (any) -> Level 3 (not) -> Level 4 (all) -> Level 5 (any)
    cond = {
        "all": [
            {"fact": "event.type", "op": "eq", "value": "TRANSFER"},
            {
                "any": [
                    {"fact": "event.rail", "op": "eq", "value": "RTGS"},
                    {
                        "not": {
                            "all": [
                                {"fact": "event.amount", "op": "lt", "value": 10000},
                                {
                                    "any": [
                                        {"fact": "event.memo", "op": "contains_any", "value": ["salary"]},
                                        {"fact": "event.risk_score", "op": "gt", "value": 10},
                                    ]
                                },
                            ]
                        }
                    },
                ]
            },
            {
                "not": {
                    "not": {
                        "any": [
                            {"fact": "event.memo", "op": "contains_any", "value": ["cashout"]},
                            {"fact": "event.amount", "op": "gte", "value": 50000},
                        ]
                    }
                }
            },
        ]
    }
    assert _eval_single(cond, payload) is expected


@pytest.mark.parametrize(
    ("leaf", "expected"),
    [
        pytest.param(
            {"fact": "event.amount", "op": "gt", "value": 99999},
            False,
            id="double_negation_present_false",
        ),
        pytest.param(
            {"fact": "event.memo", "op": "neq", "value": "x"},
            False,
            id="double_negation_missing_neq_false",
        ),
    ],
)
def test_double_negation_preserves_leaf_boolean(
    leaf: dict[str, Any], expected: bool
) -> None:
    payload = make_transfer("S-AST-DBL", 2, TS_BASE_ISO, amount=1000, memo=None)
    assert _eval_single(leaf, payload) is expected
    assert _eval_single({"not": {"not": leaf}}, payload) is expected


@pytest.mark.parametrize(
    ("kind",),
    [
        pytest.param("not_all_vs_any_not", id="demorgan_not_all_equals_any_not"),
        pytest.param("not_any_vs_all_not", id="demorgan_not_any_equals_all_not"),
    ],
)
def test_demorgan_equivalences_with_missing_and_present_facts(kind: str) -> None:
    payload = make_transfer("S-AST-DM", 2, TS_BASE_ISO, amount=5000, memo=None)
    a = {"fact": "event.amount", "op": "gte", "value": 5000}  # True
    b = {"fact": "event.memo", "op": "neq", "value": "ok"}  # missing -> False
    c = {"fact": "f.made_up_12m", "op": "not_in", "value": [0]}  # missing -> False

    if kind == "not_all_vs_any_not":
        lhs = {"not": {"all": [a, b, c]}}
        rhs = {"any": [{"not": a}, {"not": b}, {"not": c}]}
    else:
        lhs = {"not": {"any": [a, b, c]}}
        rhs = {"all": [{"not": a}, {"not": b}, {"not": c}]}

    assert _eval_single(lhs, payload) is _eval_single(rhs, payload)


# ---------------------------------------------------------------------------
# 2. All operators under type mismatches, negatives, >64-bit ints, null
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fact_name", "payload_override", "expected_val"),
    [
        pytest.param("event.amount", {"amount": 1}, True, id="int_1_vs_bool_True"),
        pytest.param("event.amount", {"amount": "1000"}, 1000, id="str_vs_int"),
        pytest.param("event.amount", {"amount": 100}, None, id="int_vs_null_expected"),
    ],
)
def test_eq_and_neq_strict_type_mismatch(
    fact_name: str, payload_override: dict[str, Any], expected_val: Any
) -> None:
    payload = make_transfer("S-TYPE-EQ", 2, TS_BASE_ISO)
    payload.update(payload_override)
    assert _eval_single({"fact": fact_name, "op": "eq", "value": expected_val}, payload) is False
    assert _eval_single({"fact": fact_name, "op": "neq", "value": expected_val}, payload) is False


def test_bool_fact_vs_int_expected_on_eq_and_neq() -> None:
    payload = make_transfer("S-TYPE-BOOL", 2, TS_BASE_ISO)
    payload["success"] = True
    assert _eval_single({"fact": "event.success", "op": "eq", "value": 1}, payload) is False
    assert _eval_single({"fact": "event.success", "op": "neq", "value": 1}, payload) is False
    payload["success"] = False
    assert _eval_single({"fact": "event.success", "op": "eq", "value": 0}, payload) is False
    assert _eval_single({"fact": "event.success", "op": "neq", "value": 0}, payload) is False


@pytest.mark.parametrize("op", ["gt", "gte", "lt", "lte"])
def test_ordering_ops_reject_bool_and_string_mismatches(op: str) -> None:
    payload = make_transfer("S-ORD-MIS", 2, TS_BASE_ISO, amount=5)
    payload["success"] = True
    payload["memo"] = "20"

    assert _eval_single({"fact": "event.success", "op": op, "value": 0}, payload) is False
    assert _eval_single({"fact": "event.success", "op": op, "value": 1}, payload) is False
    assert _eval_single({"fact": "event.amount", "op": op, "value": True}, payload) is False
    assert _eval_single({"fact": "event.memo", "op": op, "value": 10}, payload) is False
    assert _eval_single({"fact": "event.amount", "op": op, "value": "100"}, payload) is False
    assert _eval_single({"fact": "event.memo", "op": op, "value": "100"}, payload) is False


def test_in_strict_typing_and_non_list_expected() -> None:
    payload = make_transfer("S-IN", 2, TS_BASE_ISO, amount=1)
    payload["success"] = True

    assert _eval_single({"fact": "event.amount", "op": "in", "value": [True, "1", None]}, payload) is False
    assert _eval_single({"fact": "event.success", "op": "in", "value": [1, "true"]}, payload) is False
    assert _eval_single({"fact": "event.amount", "op": "in", "value": 1}, payload) is False
    assert _eval_single({"fact": "event.amount", "op": "in", "value": []}, payload) is False


def test_not_in_strict_typing_and_non_list_expected() -> None:
    payload = make_transfer("S-NOTIN", 2, TS_BASE_ISO, amount=1)
    payload["success"] = True

    # Typed mismatch entries do not count as matches, so present fact is not_in list -> True
    assert _eval_single({"fact": "event.amount", "op": "not_in", "value": [True, "1", None]}, payload) is True
    assert _eval_single({"fact": "event.success", "op": "not_in", "value": [1, "true"]}, payload) is True
    # Non-list expected -> False even for not_in
    assert _eval_single({"fact": "event.amount", "op": "not_in", "value": "1"}, payload) is False
    assert _eval_single({"fact": "event.amount", "op": "not_in", "value": []}, payload) is True


def test_negative_numbers_across_numeric_and_equality_ops() -> None:
    # Negative available_balance and negative counterparty.first_seen_days (future date)
    payload = make_transfer(
        "S-NEG",
        2,
        TS_BASE_ISO,
        first_seen="2026-12-20",
    )
    rs = _ruleset(
        _rule(
            "R-NEG",
            {
                "all": [
                    {"fact": "account.balance", "op": "eq", "value": -50_000},
                    {"fact": "account.balance", "op": "lt", "value": -10_000},
                    {"fact": "account.balance", "op": "lte", "value": -50_000},
                    {"fact": "account.balance", "op": "gt", "value": -100_000},
                    {"fact": "account.balance", "op": "gte", "value": -50_000},
                    {"fact": "account.balance", "op": "neq", "value": 50_000},
                    {"fact": "account.balance", "op": "in", "value": [-50_000, 0]},
                    {"fact": "account.balance", "op": "not_in", "value": [50_000, -1]},
                    {"fact": "counterparty.first_seen_days", "op": "eq", "value": -10},
                ]
            },
            decision="DECLINE",
            reason="MULE_ACTIVITY",
        )
    )
    res = _eval_rules(rs, payload, available_balance=-50_000)
    assert res.decision == "DECLINE"
    assert res.matched_rules == ["R-NEG"]
    assert res.facts["account.balance"] == -50_000
    assert res.facts["counterparty.first_seen_days"] == -10


def test_over_64bit_integers_exact_precision_and_comparisons() -> None:
    big = 2**70 + 1  # Exceeds 64-bit signed & float64 53-bit significand precision
    payload = make_transfer("S-BIGINT", 2, TS_BASE_ISO, amount=big)

    assert _eval_single({"fact": "event.amount", "op": "eq", "value": big}, payload) is True
    assert _eval_single({"fact": "event.amount", "op": "eq", "value": 2**70}, payload) is False
    assert _eval_single({"fact": "event.amount", "op": "neq", "value": 2**70}, payload) is True
    assert _eval_single({"fact": "event.amount", "op": "gt", "value": 2**70}, payload) is True
    assert _eval_single({"fact": "event.amount", "op": "lt", "value": 2**70 + 2}, payload) is True
    assert _eval_single({"fact": "event.amount", "op": "in", "value": [2**70, big]}, payload) is True
    assert _eval_single({"fact": "event.amount", "op": "not_in", "value": [2**70, 2**70 + 2]}, payload) is True


def test_contains_any_rejects_non_string_fact_and_non_list_or_non_str_elements() -> None:
    payload = make_transfer("S-CA-TYPE", 2, TS_BASE_ISO, amount=12345, memo="12345")
    assert _eval_single({"fact": "event.amount", "op": "contains_any", "value": ["123"]}, payload) is False
    assert _eval_single({"fact": "event.memo", "op": "contains_any", "value": "123"}, payload) is False
    assert _eval_single({"fact": "event.memo", "op": "contains_any", "value": [123, None, True]}, payload) is False
    assert _eval_single({"fact": "event.memo", "op": "contains_any", "value": []}, payload) is False


def test_is_missing_for_falsy_present_values_vs_null_and_absent() -> None:
    payload = make_transfer("S-MISS-FALSY", 2, TS_BASE_ISO, amount=0, memo="")
    payload["success"] = False
    payload["agent_id"] = None  # explicit null

    assert _eval_single({"fact": "event.amount", "op": "is_missing"}, payload) is False
    assert _eval_single({"fact": "event.memo", "op": "is_missing"}, payload) is False
    assert _eval_single({"fact": "event.success", "op": "is_missing"}, payload) is False
    assert _eval_single({"fact": "event.agent_id", "op": "is_missing"}, payload) is True
    assert _eval_single({"fact": "event.card_id", "op": "is_missing"}, payload) is True


# ---------------------------------------------------------------------------
# 3. Missing facts, unlisted event fields, non-table features
# ---------------------------------------------------------------------------


def test_missing_fact_neq_and_not_in_false_and_not_wrapper_true() -> None:
    payload_absent = make_transfer("S-MISS-1", 2, TS_BASE_ISO, memo=None)
    payload_null = make_transfer("S-MISS-2", 2, TS_BASE_ISO)
    payload_null["memo"] = None

    for p in (payload_absent, payload_null):
        neq_cond = {"fact": "event.memo", "op": "neq", "value": "safe"}
        not_in_cond = {"fact": "event.memo", "op": "not_in", "value": ["bad", "scam"]}
        assert _eval_single(neq_cond, p) is False
        assert _eval_single(not_in_cond, p) is False
        assert _eval_single({"not": neq_cond}, p) is True
        assert _eval_single({"not": not_in_cond}, p) is True


def test_missing_fact_other_operators_return_false() -> None:
    payload = make_transfer("S-MISS-OPS", 2, TS_BASE_ISO, memo=None)
    for op, val in (
        ("eq", None),
        ("eq", ""),
        ("gt", 0),
        ("gte", 0),
        ("lt", 100),
        ("lte", 100),
        ("in", [None, ""]),
        ("contains_any", [""]),
    ):
        assert _eval_single({"fact": "event.memo", "op": op, "value": val}, payload) is False


@pytest.mark.parametrize(
    ("unlisted_field", "sample_val"),
    [
        pytest.param("event.risk_score", 99, id="unlisted_event_risk_score"),
        pytest.param("event.ts", TS_BASE_ISO, id="unlisted_event_ts"),
        pytest.param("event.seq", 2, id="unlisted_event_seq"),
    ],
)
def test_unlisted_extra_event_fields_treated_as_missing_and_excluded_from_facts(
    unlisted_field: str, sample_val: Any
) -> None:
    payload = make_transfer("S-UNLIST", 2, TS_BASE_ISO)
    payload["risk_score"] = 99

    rs = _ruleset(
        _rule(
            "R-UNLIST-MISS",
            {"fact": unlisted_field, "op": "is_missing"},
            decision="HOLD",
            reason="ACCOUNT_TAKEOVER",
        ),
        _rule(
            "R-UNLIST-EQ",
            {"fact": unlisted_field, "op": "eq", "value": sample_val},
            decision="DECLINE",
            reason="MULE_ACTIVITY",
        ),
        _rule(
            "R-UNLIST-NEQ",
            {"fact": unlisted_field, "op": "neq", "value": 0},
            decision="DECLINE",
            reason="CARD_TESTING",
        ),
    )
    res = _eval_rules(rs, payload)
    assert res.matched_rules == ["R-UNLIST-MISS"]
    assert res.decision == "HOLD"
    assert unlisted_field not in res.facts


def test_non_table_feature_f_made_up_12m_treated_as_missing_and_excluded() -> None:
    payload = make_transfer("S-F-MADEUP", 2, TS_BASE_ISO)
    rs = _ruleset(
        _rule(
            "R-MADEUP-MISS",
            {"fact": "f.made_up_12m", "op": "is_missing"},
            decision="HOLD",
            reason="MULE_ACTIVITY",
        ),
        _rule(
            "R-MADEUP-GT",
            {"fact": "f.made_up_12m", "op": "gt", "value": -1},
            decision="DECLINE",
            reason="ACCOUNT_TAKEOVER",
        ),
        _rule(
            "R-MADEUP-NOTIN",
            {"fact": "f.made_up_12m", "op": "not_in", "value": [1, 2]},
            decision="DECLINE",
            reason="CARD_TESTING",
        ),
    )
    assert "f.made_up_12m" not in extract_referenced_facts(rs)
    res = _eval_rules(rs, payload)
    assert res.matched_rules == ["R-MADEUP-MISS"]
    assert "f.made_up_12m" not in res.facts


def test_counterparty_and_card_facts_missing_on_mfs_cashout() -> None:
    payload = {
        "session_id": "S-MFS-MISS",
        "seq": 2,
        "type": "MFS_CASHOUT",
        "ts": TS_BASE_ISO,
        "received_at": TS_BASE_ISO,
        "customer": make_customer("C-1"),
        "account_id": "A-1",
        "amount": 3000,
        "device_id": "D-1",
        "geo": "Dhaka",
        "agent_id": "AG-1",
    }
    rs = _ruleset(
        _rule(
            "R-MFS-MISS",
            {
                "all": [
                    {"fact": "counterparty.is_new", "op": "is_missing"},
                    {"fact": "counterparty.first_seen_days", "op": "is_missing"},
                    {"fact": "counterparty.confirmed_fraud", "op": "is_missing"},
                    {"fact": "counterparty.mins_since_beneficiary_add", "op": "is_missing"},
                    {"fact": "f.card_cnt_5m", "op": "is_missing"},
                    {"not": {"fact": "counterparty.is_new", "op": "neq", "value": True}},
                ]
            },
            decision="HOLD",
            reason="MULE_ACTIVITY",
        )
    )
    res = _eval_rules(rs, payload)
    assert res.matched_rules == ["R-MFS-MISS"]
    assert res.facts["counterparty.is_new"] is None
    assert res.facts["f.card_cnt_5m"] is None


# ---------------------------------------------------------------------------
# 4. Unicode NFC vs NFD, Bangla & Banglish, mixed case, whitespace, empty ""
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("nfc_text", "nfd_text"),
    [
        pytest.param("Caf\u00e9", "Cafe\u0301", id="latin_nfc_vs_nfd"),
        pytest.param("\u09b9\u09cb\u09ae", "\u09b9\u09c7\u09be\u09ae", id="bangla_o_kar_nfc_vs_nfd"),
        pytest.param("\u09df", "\u09af\u09bc", id="bangla_yya_single_vs_decomposed"),
    ],
)
def test_contains_any_unicode_nfc_vs_nfd_both_directions(
    nfc_text: str, nfd_text: str
) -> None:
    payload_nfd = make_transfer("S-UNI-1", 2, TS_BASE_ISO, memo=f"Pay {nfd_text} now")
    payload_nfc = make_transfer("S-UNI-2", 2, TS_BASE_ISO, memo=f"Pay {nfc_text} now")

    assert _eval_single(
        {"fact": "event.memo", "op": "contains_any", "value": [nfc_text]},
        payload_nfd,
    ) is True
    assert _eval_single(
        {"fact": "event.memo", "op": "contains_any", "value": [nfd_text]},
        payload_nfc,
    ) is True


def test_contains_any_banglish_mixed_case_and_bangla_text() -> None:
    banglish = make_transfer(
        "S-BN-1", 2, TS_BASE_ISO, memo="UrGeNt BKASH Taka Pathao Please"
    )
    assert _eval_single(
        {"fact": "event.memo", "op": "contains_any", "value": ["bkash", "NAGAD"]},
        banglish,
    ) is True
    assert _eval_single(
        {"fact": "event.memo", "op": "contains_any", "value": ["rocket", "upay"]},
        banglish,
    ) is False

    bangla = make_transfer(
        "S-BN-2", 3, TS_BASE_ISO, memo="জরুরি নগদ ক্যাশ আউট"
    )
    assert _eval_single(
        {"fact": "event.memo", "op": "contains_any", "value": ["ক্যাশ"]},
        bangla,
    ) is True
    assert _eval_single(
        {"fact": "event.memo", "op": "contains_any", "value": ["বেতন"]},
        bangla,
    ) is False


def test_eq_preserves_whitespace_and_case_no_trimming() -> None:
    payload = make_transfer("S-WS", 2, TS_BASE_ISO, memo="Cash ")

    assert _eval_single({"fact": "event.memo", "op": "eq", "value": "Cash "}, payload) is True
    assert _eval_single({"fact": "event.memo", "op": "eq", "value": "Cash"}, payload) is False
    assert _eval_single({"fact": "event.memo", "op": "eq", "value": " Cash "}, payload) is False
    assert _eval_single({"fact": "event.memo", "op": "eq", "value": "cash "}, payload) is False
    assert _eval_single({"fact": "event.memo", "op": "neq", "value": "Cash"}, payload) is True
    assert _eval_single({"fact": "event.memo", "op": "in", "value": ["Cash", "cash "]}, payload) is False

    # contains_any also preserves whitespace in the needle/haystack (no trimming)
    assert _eval_single({"fact": "event.memo", "op": "contains_any", "value": ["cash"]}, payload) is True
    assert _eval_single({"fact": "event.memo", "op": "contains_any", "value": ["cash "]}, payload) is True
    payload_no_space = make_transfer("S-WS-2", 3, TS_BASE_ISO, memo="Cash")
    assert _eval_single({"fact": "event.memo", "op": "contains_any", "value": ["cash "]}, payload_no_space) is False


def test_eq_raw_codepoint_equality_vs_contains_any_nfc_normalization() -> None:
    # "\u09b9\u09c7\u09be\u09ae" (NFD) vs "\u09b9\u09cb\u09ae" (NFC)
    nfd_word = "\u09b9\u09c7\u09be\u09ae"
    nfc_word = "\u09b9\u09cb\u09ae"
    payload = make_transfer("S-RAW-NFC", 2, TS_BASE_ISO, memo=nfd_word)

    assert _eval_single({"fact": "event.memo", "op": "eq", "value": nfc_word}, payload) is False
    assert _eval_single({"fact": "event.memo", "op": "eq", "value": nfd_word}, payload) is True
    assert _eval_single({"fact": "event.memo", "op": "contains_any", "value": [nfc_word]}, payload) is True


def test_empty_string_in_contains_any_matches_any_present_string_but_not_null() -> None:
    p_nonempty = make_transfer("S-EMP-1", 2, TS_BASE_ISO, memo="salary")
    p_empty = make_transfer("S-EMP-2", 3, TS_BASE_ISO, memo="")
    p_missing = make_transfer("S-EMP-3", 4, TS_BASE_ISO, memo=None)

    cond = {"fact": "event.memo", "op": "contains_any", "value": [""]}
    assert _eval_single(cond, p_nonempty) is True
    assert _eval_single(cond, p_empty) is True
    assert _eval_single(cond, p_missing) is False


def test_empty_string_event_memo_is_present_not_missing() -> None:
    payload = make_transfer("S-EMP-PRES", 2, TS_BASE_ISO, memo="")

    assert _eval_single({"fact": "event.memo", "op": "is_missing"}, payload) is False
    assert _eval_single({"fact": "event.memo", "op": "eq", "value": ""}, payload) is True
    assert _eval_single({"fact": "event.memo", "op": "neq", "value": "cash"}, payload) is True
    assert _eval_single({"fact": "event.memo", "op": "contains_any", "value": ["cash"]}, payload) is False
    assert _eval_single({"fact": "event.memo", "op": "contains_any", "value": []}, payload) is False


# ---------------------------------------------------------------------------
# 5. Complex multi-rule interactions
# ---------------------------------------------------------------------------


def test_negative_and_equal_priorities_unicode_codepoint_id_tie_breaking() -> None:
    payload = make_transfer("S-PRIO", 2, TS_BASE_ISO, amount=5000)
    always = {"fact": "event.type", "op": "eq", "value": "TRANSFER"}

    # Deliberately unsorted input order
    rs = _ruleset(
        _rule("R-\u0985", always, priority=0, reason="CARD_TESTING"),
        _rule("R-a", always, priority=0, reason="DORMANT_REACTIVATION"),
        _rule("R-2", always, priority=0, reason="MULE_ACTIVITY"),
        _rule("R-A", always, priority=0, reason="SOCIAL_ENGINEERING_SCAM"),
        _rule("R-10", always, priority=0, reason="ACCOUNT_TAKEOVER"),
        _rule("R-POS", always, priority=10, reason="NONE"),
        _rule("R-NEG-1", always, priority=-1, reason="NONE"),
        _rule("R-NEG-10", always, priority=-10, reason="NONE"),
    )
    res = _eval_rules(rs, payload)
    assert res.matched_rules == [
        "R-NEG-10",
        "R-NEG-1",
        "R-10",
        "R-2",
        "R-A",
        "R-a",
        "R-\u0985",
        "R-POS",
    ]
    assert res.reason_codes == [
        "ACCOUNT_TAKEOVER",
        "MULE_ACTIVITY",
        "SOCIAL_ENGINEERING_SCAM",
        "DORMANT_REACTIVATION",
        "CARD_TESTING",
    ]


def test_approve_allowlist_stop_true_short_circuits_decline_and_populates_facts() -> None:
    hist = HistoryStore()
    hist.append(
        HistoryEvent(
            seq=1,
            type="TRANSFER",
            ts=TS_BASE - timedelta(minutes=5),
            payload=make_transfer("S-ALLOW", 1, "2026-12-10T23:10:00+06:00", amount=2000),
            decision="APPROVE",
        )
    )
    payload = make_transfer("S-ALLOW", 2, TS_BASE_ISO, cp_account_id="FRAUD-CP")
    rs = _ruleset(
        _rule(
            "R-ALLOW",
            {"fact": "event.customer.segment", "op": "eq", "value": "SALARIED"},
            priority=1,
            decision="APPROVE",
            reason="NONE",
            stop=True,
        ),
        _rule(
            "R-FRAUD-DECLINE",
            {
                "all": [
                    {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True},
                    {"fact": "f.out_count_30m", "op": "gte", "value": 1},
                ]
            },
            priority=5,
            decision="DECLINE",
            reason="MULE_ACTIVITY",
            freeze=True,
            stop=False,
        ),
    )
    res = _eval_rules(
        rs,
        payload,
        history=hist,
        confirmed_fraud_payees={"FRAUD-CP"},
    )
    assert res.decision == "APPROVE"
    assert res.should_freeze is False
    assert res.matched_rules == ["R-ALLOW"]
    assert res.reason_codes == ["NONE"]
    # Enabled rules after stop=True must still have their referenced facts populated
    assert res.facts["counterparty.confirmed_fraud"] is True
    assert res.facts["f.out_count_30m"] == 1


def test_stop_true_truncates_later_freeze_rule_while_computing_its_facts() -> None:
    payload = make_transfer("S-STOP-MID", 2, TS_BASE_ISO, amount=20_000)
    always = {"fact": "event.amount", "op": "gte", "value": 10_000}
    rs = _ruleset(
        _rule(
            "R-1-HOLD",
            always,
            priority=1,
            decision="HOLD",
            reason="SOCIAL_ENGINEERING_SCAM",
            stop=False,
        ),
        _rule(
            "R-2-DECLINE-STOP",
            always,
            priority=2,
            decision="DECLINE",
            reason="MULE_ACTIVITY",
            freeze=False,
            stop=True,
        ),
        _rule(
            "R-3-FREEZE-NEVER-HIT",
            {"fact": "txn.hour", "op": "eq", "value": 23},
            priority=3,
            decision="DECLINE",
            reason="ACCOUNT_TAKEOVER",
            freeze=True,
            stop=False,
        ),
    )
    res = _eval_rules(rs, payload)
    assert res.decision == "DECLINE"
    assert res.should_freeze is False
    assert res.matched_rules == ["R-1-HOLD", "R-2-DECLINE-STOP"]
    assert res.reason_codes == ["MULE_ACTIVITY"]
    assert res.facts["txn.hour"] == 23


@pytest.mark.parametrize(
    ("decline_freeze", "expected_freeze"),
    [
        pytest.param(False, False, id="hold_plus_decline_freeze_false"),
        pytest.param(True, True, id="hold_plus_decline_freeze_true"),
    ],
)
def test_hold_and_decline_freeze_combination(
    decline_freeze: bool, expected_freeze: bool
) -> None:
    payload = make_transfer("S-FREEZE", 2, TS_BASE_ISO, amount=5000)
    always = {"fact": "event.type", "op": "eq", "value": "TRANSFER"}
    rs = _ruleset(
        _rule(
            "R-HOLD",
            always,
            priority=1,
            decision="HOLD",
            reason="ACCOUNT_TAKEOVER",
            freeze=True,  # Hypothetical freeze=True on HOLD must not trigger freeze
            stop=False,
        ),
        _rule(
            "R-DECLINE",
            always,
            priority=2,
            decision="DECLINE",
            reason="MULE_ACTIVITY",
            freeze=decline_freeze,
            stop=False,
        ),
    )
    res = _eval_rules(rs, payload)
    assert res.decision == "DECLINE"
    assert res.should_freeze is expected_freeze
    assert res.matched_rules == ["R-HOLD", "R-DECLINE"]
    assert res.reason_codes == ["MULE_ACTIVITY"]


@pytest.mark.parametrize(
    ("reasons", "expected_codes"),
    [
        pytest.param(
            ["NONE", "MULE_ACTIVITY", "ACCOUNT_TAKEOVER", "MULE_ACTIVITY", "NONE", "CARD_TESTING"],
            ["MULE_ACTIVITY", "ACCOUNT_TAKEOVER", "CARD_TESTING"],
            id="dedup_preserve_order_skip_none",
        ),
        pytest.param(
            ["NONE", "NONE", "NONE"],
            ["NONE"],
            id="all_matched_none_collapses_to_single_none",
        ),
    ],
)
def test_reason_codes_order_deduplication_and_none_fallback(
    reasons: list[str], expected_codes: list[str]
) -> None:
    payload = make_transfer("S-REASONS", 2, TS_BASE_ISO)
    always = {"fact": "event.type", "op": "eq", "value": "TRANSFER"}
    rules = [
        _rule(f"R-{idx:02d}", always, priority=idx, decision="HOLD", reason=reason)
        for idx, reason in enumerate(reasons)
    ]
    res = _eval_rules(_ruleset(*rules), payload)
    assert res.reason_codes == expected_codes


def test_disabled_rules_skipped_and_facts_excluded() -> None:
    payload = make_transfer("S-DIS", 2, TS_BASE_ISO, amount=5000)
    rs = _ruleset(
        _rule(
            "R-DISABLED",
            {
                "all": [
                    {"fact": "f.cashouts_10m", "op": "gte", "value": 0},
                    {"fact": "counterparty.mins_since_beneficiary_add", "op": "is_missing"},
                ]
            },
            priority=-100,
            enabled=False,
            decision="DECLINE",
            reason="ACCOUNT_TAKEOVER",
            freeze=True,
            stop=True,
        ),
        _rule(
            "R-ENABLED",
            {"fact": "txn.hour", "op": "eq", "value": 23},
            priority=10,
            enabled=True,
            decision="HOLD",
            reason="DORMANT_REACTIVATION",
        ),
    )
    assert extract_referenced_facts(rs) == ["txn.hour"]
    res = _eval_rules(rs, payload)
    assert res.decision == "HOLD"
    assert res.should_freeze is False
    assert res.matched_rules == ["R-ENABLED"]
    assert res.facts == {"txn.hour": 23}


@pytest.mark.parametrize(
    ("default_decision", "default_reason"),
    [
        pytest.param("HOLD", "ACCOUNT_TAKEOVER", id="default_hold"),
        pytest.param("DECLINE", "MULE_ACTIVITY", id="default_decline_never_freezes"),
    ],
)
def test_non_approve_defaults_when_no_rules_match(
    default_decision: str, default_reason: str
) -> None:
    payload = make_transfer("S-DEF", 2, TS_BASE_ISO, amount=100)
    rs = _ruleset(
        _rule(
            "R-NO-MATCH",
            {"fact": "f.out_count_30m", "op": "gte", "value": 99},
            decision="APPROVE",
            reason="NONE",
        ),
        default_decision=default_decision,
        default_reason=default_reason,
    )
    res = _eval_rules(rs, payload)
    assert res.decision == default_decision
    assert res.reason_codes == [default_reason]
    assert res.matched_rules == []
    assert res.should_freeze is False
    assert res.facts == {"f.out_count_30m": 0}


def test_combined_event_builtin_and_feature_table_rule_evaluation() -> None:
    hist = HistoryStore()
    cust = make_customer("C-COMBO", segment="ELDERLY", avg_monthly_out=10_000, home_geo="Dhaka")

    # 20 mins ago: failed LOGIN
    hist.append(
        HistoryEvent(
            seq=1,
            type="LOGIN",
            ts=TS_BASE - timedelta(minutes=20),
            payload={
                "session_id": "S-COMBO",
                "seq": 1,
                "type": "LOGIN",
                "customer": cust,
                "device_id": "D-OLD",
                "geo": "Sylhet",
                "success": False,
            },
            decision="ACK",
        )
    )
    # 12 mins ago: DEVICE_CHANGE
    hist.append(
        HistoryEvent(
            seq=2,
            type="DEVICE_CHANGE",
            ts=TS_BASE - timedelta(minutes=12),
            payload={
                "session_id": "S-COMBO",
                "seq": 2,
                "type": "DEVICE_CHANGE",
                "customer": cust,
                "old_device_id": "D-OLD",
                "new_device_id": "D-NEW",
            },
            decision="ACK",
        )
    )
    # 7 mins ago: BENEFICIARY_ADD for CP-NEW
    hist.append(
        HistoryEvent(
            seq=3,
            type="BENEFICIARY_ADD",
            ts=TS_BASE - timedelta(minutes=7),
            payload={
                "session_id": "S-COMBO",
                "seq": 3,
                "type": "BENEFICIARY_ADD",
                "customer": cust,
                "beneficiary": {
                    "account_id": "CP-NEW",
                    "bank": "Other Bank",
                    "name": "Mule",
                },
            },
            decision="ACK",
        )
    )
    # 4 mins ago: prior TRANSFER
    hist.append(
        HistoryEvent(
            seq=4,
            type="TRANSFER",
            ts=TS_BASE - timedelta(minutes=4),
            payload=make_transfer(
                "S-COMBO",
                4,
                "2026-12-10T23:11:00+06:00",
                account_id="A-COMBO",
                customer=cust,
                amount=15_000,
                device_id="D-NEW",
                geo="Sylhet",
                cp_account_id="CP-OTHER",
                memo="প্রথম \u09b9\u09c7\u09be\u09ae",
            ),
            decision="APPROVE",
        )
    )

    current = make_transfer(
        "S-COMBO",
        5,
        TS_BASE_ISO,
        account_id="A-COMBO",
        customer=cust,
        amount=25_000,
        device_id="D-NEW",
        geo="Sylhet",
        cp_account_id="CP-NEW",
        first_seen=None,
        memo="জরুরি bKash \u09b9\u09c7\u09be\u09ae",
    )

    rs = _ruleset(
        _rule(
            "R-ATO-COMBO",
            {
                "all": [
                    {"fact": "event.customer.segment", "op": "eq", "value": "ELDERLY"},
                    {"fact": "event.memo", "op": "contains_any", "value": ["bkash", "\u09b9\u09cb\u09ae"]},
                    {"fact": "account.balance", "op": "gte", "value": 25_000},
                    {"fact": "txn.hour", "op": "eq", "value": 23},
                    {"fact": "txn.geo_is_home", "op": "eq", "value": False},
                    {"fact": "txn.amount_pct_of_monthly_avg", "op": "gte", "value": 250},
                    {"fact": "counterparty.is_new", "op": "eq", "value": True},
                    {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": False},
                    {"fact": "counterparty.mins_since_beneficiary_add", "op": "lte", "value": 10},
                    {"fact": "f.failed_logins_30m", "op": "gte", "value": 1},
                    {"fact": "f.mins_since_device_change", "op": "lte", "value": 15},
                    {"fact": "f.out_count_30m", "op": "eq", "value": 1},
                    {"fact": "f.out_sum_30m_inc", "op": "eq", "value": 40_000},
                    {"fact": "f.last_memo", "op": "contains_any", "value": ["\u09b9\u09cb\u09ae"]},
                ]
            },
            priority=1,
            decision="DECLINE",
            reason="ACCOUNT_TAKEOVER",
            freeze=True,
            stop=True,
        )
    )

    res = _eval_rules(rs, current, available_balance=60_000, history=hist)
    assert res.decision == "DECLINE"
    assert res.should_freeze is True
    assert res.reason_codes == ["ACCOUNT_TAKEOVER"]
    assert res.matched_rules == ["R-ATO-COMBO"]
    assert res.facts == {
        "account.balance": 60_000,
        "txn.hour": 23,
        "txn.geo_is_home": False,
        "txn.amount_pct_of_monthly_avg": 250,
        "counterparty.is_new": True,
        "counterparty.confirmed_fraud": False,
        "counterparty.mins_since_beneficiary_add": 7,
        "f.failed_logins_30m": 1,
        "f.mins_since_device_change": 12,
        "f.out_count_30m": 1,
        "f.out_sum_30m_inc": 40_000,
        "f.last_memo": "প্রথম \u09b9\u09c7\u09be\u09ae",
    }
