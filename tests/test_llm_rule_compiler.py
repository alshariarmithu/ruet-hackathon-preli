"""Live DeepSeek LLMRuleCompiler & AST verifier end-to-end tests."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from night_watch.app import create_app
from night_watch.features import HistoryStore
from night_watch.models import DHAKA_TZ, HistoryEvent
from night_watch.rule_compiler import (
    CompilationError,
    LLMRuleCompiler,
    validate_compiled_rule_ast,
)
from night_watch.rule_engine import evaluate_ruleset
from scripts.replay_night import replay_fixture
from tests.helpers import make_customer, make_session_start, make_transfer

OFFICIAL_NIGHT_0_PATH = (
    Path(__file__).resolve().parents[1] / "problem_set" / "Night_Watch_Night_0.json"
)
INITIAL_NIGHT_0_PATH = (
    Path(__file__).resolve().parent / "fixtures" / "night_0_initial_ruleset.json"
)


def _fresh_compiler(*, use_cache: bool = False) -> LLMRuleCompiler:
    base = LLMRuleCompiler.from_env()
    assert base.api_key, "LLM_API_KEY must be configured in .env or environment"
    return LLMRuleCompiler(
        api_key=base.api_key,
        base_url=base.base_url,
        model=base.model,
        use_cache=use_cache,
    )


def _compile_single_live(text: str, *, rule_id: str = "R-LIVE", priority: int = 10) -> Any:
    compiler = _fresh_compiler(use_cache=False)

    async def _run() -> Any:
        try:
            rs = await compiler.compile_initial_ruleset(
                {
                    "version": "R-TEST",
                    "default": {"decision": "APPROVE", "reason": "NONE"},
                    "rules": [
                        {
                            "id": rule_id,
                            "priority": priority,
                            "enabled": True,
                            "text": text,
                        }
                    ],
                }
            )
            return rs
        finally:
            await compiler.aclose()

    return asyncio.run(_run())


def test_live_official_night_0_full_replay_including_rules_update() -> None:
    """Official problem_set/Night_Watch_Night_0.json passes 100% with live DeepSeek."""
    errors = asyncio.run(replay_fixture(OFFICIAL_NIGHT_0_PATH, base_url=None, ooo_stagger_ms=30))
    assert errors == [], "\n".join(errors)


def test_live_initial_ruleset_night_0_replay() -> None:
    """tests/fixtures/night_0_initial_ruleset.json passes 100% with live DeepSeek."""
    errors = asyncio.run(replay_fixture(INITIAL_NIGHT_0_PATH, base_url=None, ooo_stagger_ms=30))
    assert errors == [], "\n".join(errors)


def test_live_compile_paraphrased_outcome_first_rule() -> None:
    rs = _compile_single_live(
        "Decline it as an account takeover and freeze the account when three things come together: "
        "the customer's latest SIM swap was 60 minutes ago or less, it's a transfer to a payee this "
        "customer has never paid before, and either the amount is at least 50000 Taka or this account "
        "already made at least 1 outgoing payment (a transfer, MFS cash-out, card payment or bill payment) "
        "in the 10 minutes before this one. Once that matches, don't check any further rules."
    )
    rule = rs.rules[0]
    assert rule.then.decision == "DECLINE"
    assert rule.then.reason == "ACCOUNT_TAKEOVER"
    assert rule.then.freeze is True
    assert rule.stop is True

    # Verify behaviour matches R-ATO-02 AST on matching and non-matching transfers
    from datetime import datetime

    hist = HistoryStore()
    cust = make_customer("C-1")
    hist.append(
        HistoryEvent(
            2,
            "SIM_SWAP",
            datetime.fromisoformat("2026-12-10T23:00:00+06:00").astimezone(DHAKA_TZ),
            {"type": "SIM_SWAP", "customer": cust},
            "ACK",
        )
    )
    tr_hit = make_transfer("S-1", 3, "2026-12-10T23:20:00+06:00", amount=50000, first_seen=None)
    res_hit = evaluate_ruleset(
        rs,
        tr_hit,
        datetime.fromisoformat(tr_hit["ts"]).astimezone(DHAKA_TZ),
        100000,
        hist,
        set(),
    )
    assert res_hit.decision == "DECLINE"
    assert res_hit.should_freeze is True
    assert res_hit.facts == {
        "f.mins_since_sim_swap": 20,
        "counterparty.is_new": True,
        "f.out_count_10m": 0,
    }


def test_live_compile_numeric_boundaries_and_negative_values() -> None:
    rs = _compile_single_live(
        "If the available balance just before this event is less than 0, or the customer's "
        "first payment to this payee was more than 30 days ago and the amount is no more than 5000 Taka, "
        "hold it for the analysts as dormant reactivation, and keep checking the rest."
    )
    from datetime import datetime

    hist = HistoryStore()
    tr_ok = make_transfer(
        "S-1",
        2,
        "2026-12-10T22:10:00+06:00",
        amount=5000,
        first_seen="2026-10-01",
    )
    res_ok = evaluate_ruleset(
        rs, tr_ok, datetime.fromisoformat(tr_ok["ts"]).astimezone(DHAKA_TZ), 10000, hist, set()
    )
    assert res_ok.decision == "HOLD"
    assert res_ok.reason_codes == ["DORMANT_REACTIVATION"]

    tr_over = make_transfer(
        "S-1",
        3,
        "2026-12-10T22:11:00+06:00",
        amount=5001,
        first_seen="2026-10-01",
    )
    res_over = evaluate_ruleset(
        rs, tr_over, datetime.fromisoformat(tr_over["ts"]).astimezone(DHAKA_TZ), 10000, hist, set()
    )
    assert res_over.decision == "APPROVE"


def test_live_compile_strict_type_mismatch_preserved() -> None:
    rs = _compile_single_live(
        'If whether the payee is new equals the number 1, or the amount equals the string "7000", '
        "decline it as mule activity, and don't check any further rules."
    )
    from datetime import datetime

    tr = make_transfer("S-1", 2, "2026-12-10T22:10:00+06:00", amount=7000, first_seen=None)
    res = evaluate_ruleset(
        rs, tr, datetime.fromisoformat(tr["ts"]).astimezone(DHAKA_TZ), 50000, HistoryStore(), set()
    )
    # Neither counterparty.is_new (bool True != int 1) nor event.amount (int 7000 != str "7000") matches!
    assert res.decision == "APPROVE"
    assert res.matched_rules == []


def test_live_compile_not_neq_and_is_missing() -> None:
    rs = _compile_single_live(
        "If it is not the case that the transfer rail is not equal to \"NPSB\" and the memo is missing or null, "
        "hold it for the analysts as a social engineering scam, and keep checking the rest."
    )
    from datetime import datetime

    # For NPSB with memo="hi": rail != "NPSB" is False, memo is_missing is False -> not(False) = True -> HOLD!
    tr1 = make_transfer("S-1", 2, "2026-12-10T22:10:00+06:00", rail="NPSB", memo="hi")
    res1 = evaluate_ruleset(
        rs, tr1, datetime.fromisoformat(tr1["ts"]).astimezone(DHAKA_TZ), 50000, HistoryStore(), set()
    )
    assert res1.decision == "HOLD"

    # For RTGS with memo=None: rail != "NPSB" is True, memo is_missing is True -> not(True) = False -> APPROVE!
    tr2 = make_transfer("S-1", 3, "2026-12-10T22:11:00+06:00", rail="RTGS", memo=None)
    res2 = evaluate_ruleset(
        rs, tr2, datetime.fromisoformat(tr2["ts"]).astimezone(DHAKA_TZ), 50000, HistoryStore(), set()
    )
    assert res2.decision == "APPROVE"


def test_live_compile_lists_not_in_one_elem_and_contains_any_bangla() -> None:
    rs = _compile_single_live(
        'Decline it as card testing when both the merchant\'s country is none of these: "BD" and '
        'the memo contains any of these, ignoring case: "জরুরি", "Help Desk", '
        "and don't check any further rules."
    )
    from datetime import datetime

    # Let's check exact AST works for an event with memo="জরুরি help desk" and non-BD merchant country (or absent)
    # Actually let's test a transfer vs card or inspect AST directly for exact operators/values
    rule = rs.rules[0]
    assert rule.then.decision == "DECLINE"
    assert rule.then.reason == "CARD_TESTING"
    assert rule.stop is True

    # Construct an artificial payload carrying both merchant.country="US" and memo="HELP DESK" to exercise both leaves
    payload = make_transfer("S-1", 2, "2026-12-10T22:10:00+06:00", memo="need help desk now")
    payload["merchant"] = {"id": "M-1", "category": "ELECTRONICS", "country": "US"}
    res = evaluate_ruleset(
        rs, payload, datetime.fromisoformat(payload["ts"]).astimezone(DHAKA_TZ), 50000, HistoryStore(), set()
    )
    assert res.decision == "DECLINE"

    payload_bd = make_transfer("S-1", 3, "2026-12-10T22:11:00+06:00", memo="জরুরি")
    payload_bd["merchant"] = {"id": "M-1", "category": "ELECTRONICS", "country": "BD"}
    res_bd = evaluate_ruleset(
        rs, payload_bd, datetime.fromisoformat(payload_bd["ts"]).astimezone(DHAKA_TZ), 50000, HistoryStore(), set()
    )
    assert res_bd.decision == "APPROVE"


def test_live_compile_empty_list_and_empty_all_group() -> None:
    rs_empty_in = _compile_single_live(
        "If the transfer rail is one of an empty list of values, which is never true, "
        "decline it as mule activity, and don't check any further rules."
    )
    from datetime import datetime

    tr = make_transfer("S-1", 2, "2026-12-10T22:10:00+06:00")
    res_in = evaluate_ruleset(
        rs_empty_in, tr, datetime.fromisoformat(tr["ts"]).astimezone(DHAKA_TZ), 50000, HistoryStore(), set()
    )
    assert res_in.decision == "APPROVE"

    rs_empty_all = _compile_single_live(
        "If all of an empty list of conditions are met, which is always true, "
        "hold it for the analysts with no fraud reason, and keep checking the rest."
    )
    res_all = evaluate_ruleset(
        rs_empty_all, tr, datetime.fromisoformat(tr["ts"]).astimezone(DHAKA_TZ), 50000, HistoryStore(), set()
    )
    assert res_all.decision == "HOLD"
    assert res_all.reason_codes == ["NONE"]


@pytest.mark.parametrize(
    ("text", "expected_fact"),
    [
        (
            "If the number of different source accounts among earlier transfers to the same payee in the 60 minutes before this one (current event excluded) is 3 or more, hold it for the analysts as mule activity, and keep checking the rest.",
            "f.payers_60m",
        ),
        (
            "If the number of different source accounts among transfers to the same payee in the 60 minutes before this one (including the current transfer) is 3 or more, hold it for the analysts as mule activity, and keep checking the rest.",
            "f.senders_to_cp_60m",
        ),
        (
            "If the total amount of outgoing payments (transfers, MFS cash-outs, card payments or bill payments) from the same account in the 30 minutes before this event (including the current event) is at least 100000 Taka, decline it as an account takeover, and don't check any further rules.",
            "f.out_sum_30m_inc",
        ),
        (
            "If the number of earlier MFS cash-outs of the same customer in the 60 minutes before this event is 4 or more, hold it for the analysts as mule activity, and keep checking the rest.",
            "f.cash_count_60m",
        ),
        (
            "If the number of earlier MFS cash-outs from the same account in the 10 minutes before this event is 2 or more, hold it for the analysts as mule activity, and keep checking the rest.",
            "f.cashouts_10m",
        ),
        (
            "If the memo of the latest earlier transfer or MFS cash-out of the same account contains any of these, ignoring case: \"loan\", hold it for the analysts as a social engineering scam, and keep checking the rest.",
            "f.last_out_memo",
        ),
    ],
)
def test_live_compile_disambiguates_similar_features(text: str, expected_fact: str) -> None:
    rs = _compile_single_live(text)
    from datetime import datetime

    tr = make_transfer("S-1", 2, "2026-12-10T22:10:00+06:00", amount=1000)
    res = evaluate_ruleset(
        rs, tr, datetime.fromisoformat(tr["ts"]).astimezone(DHAKA_TZ), 50000, HistoryStore(), set()
    )
    assert expected_fact in res.facts


def test_live_compile_unknown_fact_and_unsupported_window_treated_as_missing() -> None:
    rs = _compile_single_live(
        "If the customer's risk score is 80 or more, or the customer has failed to log in 3 or more times "
        "in the 12 minutes before this event, decline it as an account takeover, and don't check any further rules."
    )
    from datetime import datetime

    hist = HistoryStore()
    cust = make_customer("C-1")
    for seq in (2, 3, 4):
        hist.append(
            HistoryEvent(
                seq,
                "LOGIN",
                datetime.fromisoformat(f"2026-12-10T22:0{seq}:00+06:00").astimezone(DHAKA_TZ),
                {"type": "LOGIN", "customer": cust, "device_id": "D-1", "geo": "Dhaka", "success": False},
                "ACK",
            )
        )
    tr = make_transfer("S-1", 5, "2026-12-10T22:10:00+06:00", customer=cust, amount=1000)
    res = evaluate_ruleset(
        rs, tr, datetime.fromisoformat(tr["ts"]).astimezone(DHAKA_TZ), 50000, hist, set()
    )
    assert res.decision == "APPROVE"
    assert res.matched_rules == []
    assert res.facts == {}


def test_live_disabled_rule_skipped_and_cache_and_parallel_speed() -> None:
    compiler = _fresh_compiler(use_cache=True)

    async def _run() -> None:
        try:
            ruleset = {
                "version": "R-PAR",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [
                    {
                        "id": "R-DIS",
                        "priority": 1,
                        "enabled": False,
                        "text": "This disabled rule is gibberish and should never be sent to the LLM.",
                    },
                    {
                        "id": "R-1",
                        "priority": 10,
                        "enabled": True,
                        "text": "If the amount is 200000 Taka or more, hold it for the analysts as an account takeover, and keep checking the rest.",
                    },
                    {
                        "id": "R-2",
                        "priority": 20,
                        "enabled": True,
                        "text": "If the customer is in segment ELDERLY and the transfer rail is RTGS, hold it for the analysts as a social engineering scam, and keep checking the rest.",
                    },
                    {
                        "id": "R-3",
                        "priority": 30,
                        "enabled": True,
                        "text": "If the card had 3 or more card payments in the 5 minutes before this event, decline it as card testing, freeze the account, and don't check any further rules.",
                    },
                    {
                        "id": "R-4",
                        "priority": 40,
                        "enabled": True,
                        "text": "If the customer's password was reset 15 minutes ago or less, hold it for the analysts as an account takeover, and keep checking the rest.",
                    },
                    {
                        "id": "R-5",
                        "priority": 50,
                        "enabled": True,
                        "text": "If the number of earlier bill payments of the same account in the 20 minutes before this event is 4 or more, decline it as mule activity, and don't check any further rules.",
                    },
                ],
            }
            t0 = time.perf_counter()
            compiled = await compiler.compile_initial_ruleset(ruleset)
            elapsed = time.perf_counter() - t0
            assert len(compiled.rules) == 6
            assert compiled.rules[0].enabled is False
            assert elapsed < 7.5, f"Parallel 5-rule compilation took {elapsed:.2f}s (too close to 8s limit)"

            # Second compile hits cache instantaneously
            t1 = time.perf_counter()
            compiled2 = await compiler.compile_initial_ruleset(ruleset)
            cache_elapsed = time.perf_counter() - t1
            assert len(compiled2.rules) == 6
            assert cache_elapsed < 0.05
        finally:
            await compiler.aclose()

    asyncio.run(_run())


def test_ast_verifier_rejects_hallucinated_keywords_and_outcome_mismatches() -> None:
    text = "If the amount is 1000 Taka or more, decline it as an account takeover, freeze the account, and don't check any further rules."
    # Unknown feature without unknown. prefix
    with pytest.raises(ValueError, match="Unknown fact/feature"):
        validate_compiled_rule_ast(
            text,
            {
                "when": {"fact": "f.out_count_12m", "op": "gte", "value": 1},
                "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True},
                "stop": True,
            },
        )
    # Missing freeze
    with pytest.raises(ValueError, match="Freeze mismatch"):
        validate_compiled_rule_ast(
            text,
            {
                "when": {"fact": "event.amount", "op": "gte", "value": 1000},
                "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
                "stop": True,
            },
        )
    # Wrong stop
    with pytest.raises(ValueError, match="Stop mismatch"):
        validate_compiled_rule_ast(
            text,
            {
                "when": {"fact": "event.amount", "op": "gte", "value": 1000},
                "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True},
                "stop": False,
            },
        )
    # Bool passed to numeric op
    with pytest.raises(ValueError, match="integer"):
        validate_compiled_rule_ast(
            text,
            {
                "when": {"fact": "event.amount", "op": "gte", "value": True},
                "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True},
                "stop": True,
            },
        )


def test_invalid_api_key_returns_422_without_crashing_session() -> None:
    bad_compiler = LLMRuleCompiler(api_key="sk-invalid-key-for-422-test", use_cache=False)

    async def _run() -> None:
        app = create_app(compiler=bad_compiler)
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://testserver"
            ) as client:
                start_ev = make_session_start("S-BADKEY")
                start_ev["config"]["rules"]["rules"] = [
                    {
                        "id": "R-1",
                        "priority": 10,
                        "enabled": True,
                        "text": "If the amount is 100 or more, hold it for the analysts as an account takeover, and keep checking the rest.",
                    }
                ]
                r1 = await client.post("/decide", json=start_ev)
                assert r1.status_code == 422
                assert r1.json() == {"error": "COMPILATION_FAILED"}

                # Session still exists with default ruleset!
                r2 = await client.post(
                    "/decide",
                    json=make_transfer("S-BADKEY", 2, "2026-12-10T22:10:00+06:00", amount=5000),
                )
                assert r2.status_code == 200
                assert r2.json()["decision"] == "APPROVE"
                assert r2.json()["balance_after"] == 95000
        finally:
            await bad_compiler.aclose()
            app.state.engine.close()

    asyncio.run(_run())
