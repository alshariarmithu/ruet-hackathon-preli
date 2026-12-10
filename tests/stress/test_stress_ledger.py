"""Adversarial stress tests for BankLedger, SessionState sequencing/422 handling,
hold capacity, INTERNAL transfers, and ANALYST_VERDICT mechanics.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from typing import Any, Iterator

import httpx
import pytest
from starlette.testclient import TestClient

from night_watch.app import create_app
from night_watch.models import CompiledRule, CompiledRuleset, RuleOutcome
from night_watch.rule_compiler import CompilationError, RuleCompiler
from tests.helpers import (
    StaticTestCompiler,
    make_customer,
    make_session_start,
    make_transfer,
)

BASE_TS = "2026-12-10T22:00:00+06:00"


@contextmanager
def _client_ctx(compiler: RuleCompiler | None = None) -> Iterator[TestClient]:
    app = create_app(compiler=compiler)
    with TestClient(app) as client:
        yield client


def _post(client: TestClient, event: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    resp = client.post("/decide", json=event)
    return resp.status_code, resp.json()


def _make_ruleset(
    *rules: CompiledRule,
    version: str = "R-1",
    default_decision: str = "APPROVE",
    default_reason: str = "NONE",
) -> CompiledRuleset:
    return CompiledRuleset(
        version=version,
        default_decision=default_decision,
        default_reason=default_reason,
        rules=tuple(rules),
    )


def _rule(
    rule_id: str,
    *,
    priority: int = 10,
    when: dict[str, Any],
    decision: str,
    reason: str = "MULE_ACTIVITY",
    freeze: bool = False,
    stop: bool = False,
) -> CompiledRule:
    return CompiledRule(
        id=rule_id,
        priority=priority,
        enabled=True,
        when=when,
        then=RuleOutcome(decision=decision, reason=reason, freeze=freeze),
        stop=stop,
    )


def _make_salary_credit(
    session_id: str,
    seq: int,
    ts: str = BASE_TS,
    *,
    account_id: str = "A-1",
    amount: int = 5000,
    source: str = "ACME Corp",
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": seq,
        "type": "SALARY_CREDIT",
        "ts": ts,
        "received_at": ts,
        "customer": make_customer("C-1"),
        "account_id": account_id,
        "amount": amount,
        "source": source,
    }


def _make_remittance_in(
    session_id: str,
    seq: int,
    ts: str = BASE_TS,
    *,
    account_id: str = "A-1",
    amount: int = 5000,
    source_country: str = "UAE",
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": seq,
        "type": "REMITTANCE_IN",
        "ts": ts,
        "received_at": ts,
        "customer": make_customer("C-1"),
        "account_id": account_id,
        "amount": amount,
        "source_country": source_country,
    }


def _make_mfs_cashout(
    session_id: str,
    seq: int,
    ts: str = BASE_TS,
    *,
    account_id: str = "A-1",
    amount: int = 1000,
    agent_id: str = "AG-1",
    geo: str = "Dhaka",
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": seq,
        "type": "MFS_CASHOUT",
        "ts": ts,
        "received_at": ts,
        "customer": make_customer("C-1"),
        "account_id": account_id,
        "amount": amount,
        "agent_id": agent_id,
        "geo": geo,
    }


def _make_card_txn(
    session_id: str,
    seq: int,
    ts: str = BASE_TS,
    *,
    account_id: str = "A-1",
    amount: int = 1000,
    card_id: str = "CARD-1",
    entry_mode: str = "ONLINE",
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": seq,
        "type": "CARD_TXN",
        "ts": ts,
        "received_at": ts,
        "customer": make_customer("C-1"),
        "account_id": account_id,
        "amount": amount,
        "card_id": card_id,
        "merchant": {"id": "M-1", "category": "RETAIL", "country": "BD"},
        "entry_mode": entry_mode,
    }


def _make_bill_pay(
    session_id: str,
    seq: int,
    ts: str = BASE_TS,
    *,
    account_id: str = "A-1",
    amount: int = 1000,
    biller_category: str = "UTILITY",
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": seq,
        "type": "BILL_PAY",
        "ts": ts,
        "received_at": ts,
        "customer": make_customer("C-1"),
        "account_id": account_id,
        "amount": amount,
        "biller_category": biller_category,
    }


def _make_money_out(
    event_type: str,
    session_id: str,
    seq: int,
    ts: str = BASE_TS,
    *,
    account_id: str = "A-1",
    amount: int = 1000,
) -> dict[str, Any]:
    if event_type == "MFS_CASHOUT":
        return _make_mfs_cashout(
            session_id, seq, ts, account_id=account_id, amount=amount
        )
    if event_type == "CARD_TXN":
        return _make_card_txn(
            session_id, seq, ts, account_id=account_id, amount=amount
        )
    if event_type == "BILL_PAY":
        return _make_bill_pay(
            session_id, seq, ts, account_id=account_id, amount=amount
        )
    return make_transfer(
        session_id, seq, ts, account_id=account_id, amount=amount
    )


def _make_verdict(
    session_id: str,
    seq: int,
    ref_seq: int,
    verdict: str,
    ts: str = "2026-12-10T22:05:00+06:00",
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": seq,
        "type": "ANALYST_VERDICT",
        "ts": ts,
        "received_at": ts,
        "ref_seq": ref_seq,
        "verdict": verdict,
    }


def _make_login(
    session_id: str,
    seq: int,
    ts: str = BASE_TS,
    *,
    device_id: str = "D-1",
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": seq,
        "type": "LOGIN",
        "ts": ts,
        "received_at": ts,
        "customer": make_customer("C-1"),
        "device_id": device_id,
        "geo": "Dhaka",
        "success": True,
    }


def _make_rules_update(
    session_id: str,
    seq: int,
    ts: str = "2026-12-10T22:02:00+06:00",
    *,
    version: str = "R-2",
    default_decision: str = "APPROVE",
    default_reason: str = "NONE",
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": seq,
        "type": "RULES_UPDATE",
        "ts": ts,
        "received_at": ts,
        "rules": {
            "version": version,
            "default": {"decision": default_decision, "reason": default_reason},
            "rules": [],
        },
    }


class _DelayedCompiler(RuleCompiler):
    """Test compiler that yields to the event loop before returning or raising."""

    def __init__(
        self,
        initial: CompiledRuleset | Exception,
        updates: list[CompiledRuleset | Exception] | None = None,
        delay_s: float = 0.02,
    ) -> None:
        self._initial = initial
        self._updates = list(updates or [])
        self._delay_s = delay_s

    async def compile_initial_ruleset(
        self, raw_ruleset: dict[str, Any]
    ) -> CompiledRuleset:
        await asyncio.sleep(self._delay_s)
        if isinstance(self._initial, Exception):
            raise self._initial
        return self._initial

    async def compile_ruleset_update(
        self,
        raw_ruleset: dict[str, Any],
        current_ruleset: CompiledRuleset,
    ) -> CompiledRuleset:
        await asyncio.sleep(self._delay_s)
        if not self._updates:
            return current_ruleset
        nxt = self._updates.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


# ---------------------------------------------------------------------------
# 1. Pipeline step precedence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("money_in_type", ["SALARY_CREDIT", "REMITTANCE_IN"])
def test_step1_money_in_credits_frozen_account_and_ignores_rules(
    money_in_type: str,
) -> None:
    sid = f"S-PREC-IN-{money_in_type}"
    freeze_rule = _rule(
        "R-FREEZE",
        when={"fact": "event.amount", "op": "gte", "value": 1},
        decision="DECLINE",
        reason="ACCOUNT_TAKEOVER",
        freeze=True,
    )
    compiler = StaticTestCompiler(
        _make_ruleset(
            freeze_rule,
            default_decision="DECLINE",
            default_reason="MULE_ACTIVITY",
        )
    )
    with _client_ctx(compiler) as client:
        st, _ = _post(
            client,
            make_session_start(
                sid,
                accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}],
            ),
        )
        assert st == 200

        # Freeze A-1 via money-out DECLINE(freeze=True)
        st, body = _post(client, make_transfer(sid, 2, BASE_TS, amount=2000))
        assert st == 200
        assert body["decision"] == "DECLINE"
        assert body["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]
        assert body["balance_after"] == 10000

        # Step 1 money-in must still APPROVE, credit balance, ignore rules, and not unfreeze
        ev = (
            _make_salary_credit(sid, 3, BASE_TS, amount=7500)
            if money_in_type == "SALARY_CREDIT"
            else _make_remittance_in(sid, 3, BASE_TS, amount=7500)
        )
        st, body = _post(client, ev)
        assert st == 200
        assert body["decision"] == "APPROVE"
        assert body["reason_codes"] == ["NONE"]
        assert body["matched_rules"] == []
        assert body["actions"] == []
        assert body["balance_after"] == 17500

        # Account remains frozen for subsequent money-out
        st, body = _post(client, make_transfer(sid, 4, BASE_TS, amount=100))
        assert st == 200
        assert body["decision"] == "DECLINE"
        assert body["reason_codes"] == ["ACCOUNT_FROZEN"]
        assert body["balance_after"] == 17500


def test_step2_frozen_beats_insufficient_funds_and_rules_with_facts_empty() -> None:
    sid = "S-PREC-FROZEN-VS-NSF"
    # Rule references a computed fact (txn.hour) and would otherwise match & freeze
    rule = _rule(
        "R-ALL",
        when={"fact": "txn.hour", "op": "gte", "value": 0},
        decision="DECLINE",
        reason="SOCIAL_ENGINEERING_SCAM",
        freeze=True,
    )
    compiler = StaticTestCompiler(_make_ruleset(rule))
    with _client_ctx(compiler) as client:
        _post(
            client,
            make_session_start(
                sid,
                accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 5000}],
            ),
        )
        # Trigger freeze with affordable amount
        _, b1 = _post(client, make_transfer(sid, 2, BASE_TS, amount=1000))
        assert b1["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]

        # Now frozen A-1 sends amount > balance: Step 2 ACCOUNT_FROZEN must beat Step 3 & Step 4
        _, b2 = _post(client, make_transfer(sid, 3, BASE_TS, amount=99999))
        assert b2["decision"] == "DECLINE"
        assert b2["reason_codes"] == ["ACCOUNT_FROZEN"]
        assert b2["matched_rules"] == []
        assert b2["actions"] == []
        assert b2["balance_after"] == 5000
        assert not b2.get("facts")


@pytest.mark.parametrize("money_out_type", ["MFS_CASHOUT", "CARD_TXN", "BILL_PAY"])
def test_step2_frozen_beats_step4_rules_across_money_out_types(
    money_out_type: str,
) -> None:
    sid = f"S-PREC-FROZEN-{money_out_type}"
    rule = _rule(
        "R-OUT",
        when={"fact": "account.balance", "op": "gte", "value": 0},
        decision="DECLINE",
        reason="CARD_TESTING",
        freeze=True,
    )
    compiler = StaticTestCompiler(_make_ruleset(rule))
    with _client_ctx(compiler) as client:
        _post(
            client,
            make_session_start(
                sid,
                accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}],
            ),
        )
        # Freeze A-1 on seq=2
        _, b1 = _post(client, make_transfer(sid, 2, BASE_TS, amount=100))
        assert b1["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]

        # Subsequent money-out type hits Step 2 ACCOUNT_FROZEN without evaluating rules
        _, b2 = _post(client, _make_money_out(money_out_type, sid, 3, amount=500))
        assert b2["decision"] == "DECLINE"
        assert b2["reason_codes"] == ["ACCOUNT_FROZEN"]
        assert b2["matched_rules"] == []
        assert b2["actions"] == []
        assert not b2.get("facts")


def test_step3_insufficient_funds_boundary_balance_eq_amount_minus_one_beats_step4() -> None:
    sid = "S-PREC-NSF-MINUS1"
    rule = _rule(
        "R-FREEZE-BIG",
        when={"fact": "event.amount", "op": "gte", "value": 5000},
        decision="DECLINE",
        reason="ACCOUNT_TAKEOVER",
        freeze=True,
    )
    compiler = StaticTestCompiler(_make_ruleset(rule))
    with _client_ctx(compiler) as client:
        _post(
            client,
            make_session_start(
                sid,
                accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}],
            ),
        )
        # balance == amount - 1 (10000 vs 10001): Step 3 INSUFFICIENT_FUNDS beats Step 4 freeze
        _, b1 = _post(client, make_transfer(sid, 2, BASE_TS, amount=10001))
        assert b1["decision"] == "DECLINE"
        assert b1["reason_codes"] == ["INSUFFICIENT_FUNDS"]
        assert b1["matched_rules"] == []
        assert b1["actions"] == []
        assert b1["balance_after"] == 10000
        assert not b1.get("facts")

        # Verify account was NOT frozen by Step 4: small transfer succeeds
        _, b2 = _post(client, make_transfer(sid, 3, BASE_TS, amount=1000))
        assert b2["decision"] == "APPROVE"
        assert b2["balance_after"] == 9000


def test_step3_exact_balance_equals_amount_reaches_step4_approve_and_freeze() -> None:
    sid = "S-PREC-EXACT-BAL"
    rule = _rule(
        "R-EXACT-FREEZE",
        when={"fact": "event.amount", "op": "gte", "value": 10000},
        decision="DECLINE",
        reason="MULE_ACTIVITY",
        freeze=True,
    )
    compiler = StaticTestCompiler(_make_ruleset(rule))
    with _client_ctx(compiler) as client:
        _post(
            client,
            make_session_start(
                sid,
                accounts=[
                    {"account_id": "A-1", "customer_id": "C-1", "balance": 5000},
                    {"account_id": "A-2", "customer_id": "C-2", "balance": 10000},
                ],
            ),
        )
        # A-1: amount == balance (5000) passes Step 3 and approves down to 0
        _, b1 = _post(client, make_transfer(sid, 2, BASE_TS, account_id="A-1", amount=5000))
        assert b1["decision"] == "APPROVE"
        assert b1["balance_after"] == 0

        # A-2: amount == balance (10000) passes Step 3 and hits Step 4 freeze rule
        _, b2 = _post(
            client,
            make_transfer(
                sid,
                3,
                BASE_TS,
                account_id="A-2",
                customer=make_customer("C-2"),
                amount=10000,
            ),
        )
        assert b2["decision"] == "DECLINE"
        assert b2["reason_codes"] == ["MULE_ACTIVITY"]
        assert b2["matched_rules"] == ["R-EXACT-FREEZE"]
        assert b2["actions"] == [{"type": "FREEZE", "account_id": "A-2"}]
        assert b2["balance_after"] == 10000


# ---------------------------------------------------------------------------
# 2. Hold reservation lifecycle
# ---------------------------------------------------------------------------


def test_hold_reserves_balance_causes_nsf_and_fraud_verdict_releases() -> None:
    sid = "S-HOLD-FRAUD-REL"
    hold_rule = _rule(
        "R-HOLD",
        when={"fact": "event.amount", "op": "gte", "value": 7000},
        decision="HOLD",
        reason="MULE_ACTIVITY",
    )
    compiler = StaticTestCompiler(_make_ruleset(hold_rule))
    with _client_ctx(compiler) as client:
        _post(
            client,
            make_session_start(
                sid,
                accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}],
            ),
        )
        _, b1 = _post(client, make_transfer(sid, 2, BASE_TS, amount=7000))
        assert b1["decision"] == "HOLD"
        assert b1["balance_after"] == 3000

        # Reserved funds unavailable -> 4000 hits INSUFFICIENT_FUNDS
        _, b2 = _post(client, make_transfer(sid, 3, BASE_TS, amount=4000))
        assert b2["decision"] == "DECLINE"
        assert b2["reason_codes"] == ["INSUFFICIENT_FUNDS"]
        assert b2["balance_after"] == 3000

        # FRAUD verdict releases the 7000 hold back to 10000
        _, v1 = _post(client, _make_verdict(sid, 4, ref_seq=2, verdict="FRAUD"))
        assert v1["decision"] == "ACK"

        # Subsequent 4000 now succeeds
        _, b3 = _post(client, make_transfer(sid, 5, BASE_TS, amount=4000))
        assert b3["decision"] == "APPROVE"
        assert b3["balance_after"] == 6000


def test_hold_legit_verdict_keeps_funds_debited_permanently() -> None:
    sid = "S-HOLD-LEGIT-KEEP"
    hold_rule = _rule(
        "R-HOLD",
        when={"fact": "event.amount", "op": "gte", "value": 7000},
        decision="HOLD",
        reason="MULE_ACTIVITY",
    )
    compiler = StaticTestCompiler(_make_ruleset(hold_rule))
    with _client_ctx(compiler) as client:
        _post(
            client,
            make_session_start(
                sid,
                accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}],
            ),
        )
        _, b1 = _post(client, make_transfer(sid, 2, BASE_TS, amount=7000))
        assert b1["decision"] == "HOLD"
        assert b1["balance_after"] == 3000

        _, v1 = _post(client, _make_verdict(sid, 3, ref_seq=2, verdict="LEGIT"))
        assert v1["decision"] == "ACK"

        # Funds remain debited -> 3001 still hits INSUFFICIENT_FUNDS, 3000 succeeds
        _, b2 = _post(client, make_transfer(sid, 4, BASE_TS, amount=3001))
        assert b2["reason_codes"] == ["INSUFFICIENT_FUNDS"]
        _, b3 = _post(client, make_transfer(sid, 5, BASE_TS, amount=3000))
        assert b3["decision"] == "APPROVE"
        assert b3["balance_after"] == 0


def test_multiple_concurrent_holds_selective_legit_and_fraud_release() -> None:
    sid = "S-HOLD-MULTI"
    hold_rule = _rule(
        "R-HOLD",
        when={"fact": "event.amount", "op": "gte", "value": 4000},
        decision="HOLD",
        reason="MULE_ACTIVITY",
    )
    compiler = StaticTestCompiler(_make_ruleset(hold_rule))
    with _client_ctx(compiler) as client:
        _post(
            client,
            make_session_start(
                sid,
                hold_capacity_per_hour=5,
                accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}],
            ),
        )
        _, h1 = _post(client, make_transfer(sid, 2, BASE_TS, amount=4000))
        assert h1["decision"] == "HOLD"
        assert h1["balance_after"] == 6000

        _, h2 = _post(client, make_transfer(sid, 3, BASE_TS, amount=5000))
        assert h2["decision"] == "HOLD"
        assert h2["balance_after"] == 1000

        # Resolve first hold as LEGIT (stays debited), second as FRAUD (releases 5000)
        _post(client, _make_verdict(sid, 4, ref_seq=2, verdict="LEGIT"))
        _, nsf = _post(client, make_transfer(sid, 5, BASE_TS, amount=1500))
        assert nsf["reason_codes"] == ["INSUFFICIENT_FUNDS"]

        _post(client, _make_verdict(sid, 6, ref_seq=3, verdict="FRAUD"))
        _, ok = _post(client, make_transfer(sid, 7, BASE_TS, amount=6000))
        assert ok["decision"] == "HOLD"
        assert ok["balance_after"] == 0


@pytest.mark.parametrize(
    ("money_out_type", "verdict", "expected_final_avail"),
    [
        ("MFS_CASHOUT", "FRAUD", 10000),
        ("CARD_TXN", "LEGIT", 3000),
    ],
)
def test_hold_lifecycle_on_non_transfer_money_out(
    money_out_type: str,
    verdict: str,
    expected_final_avail: int,
) -> None:
    sid = f"S-HOLD-{money_out_type}-{verdict}"
    hold_rule = _rule(
        "R-HOLD-NONXFER",
        when={
            "all": [
                {"fact": "event.type", "op": "neq", "value": "TRANSFER"},
                {"fact": "event.amount", "op": "gte", "value": 7000},
            ]
        },
        decision="HOLD",
        reason="CARD_TESTING",
    )
    compiler = StaticTestCompiler(_make_ruleset(hold_rule))
    with _client_ctx(compiler) as client:
        _post(
            client,
            make_session_start(
                sid,
                accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}],
            ),
        )
        _, b1 = _post(client, _make_money_out(money_out_type, sid, 2, amount=7000))
        assert b1["decision"] == "HOLD"
        assert b1["balance_after"] == 3000

        _post(client, _make_verdict(sid, 3, ref_seq=2, verdict=verdict))

        # Probe exact available balance via TRANSFER (excluded from R-HOLD-NONXFER)
        _, nsf = _post(
            client,
            make_transfer(sid, 4, BASE_TS, amount=expected_final_avail + 1),
        )
        assert nsf["reason_codes"] == ["INSUFFICIENT_FUNDS"]

        _, b2 = _post(
            client,
            make_transfer(sid, 5, BASE_TS, amount=expected_final_avail),
        )
        assert b2["decision"] == "APPROVE"
        assert b2["balance_after"] == 0


# ---------------------------------------------------------------------------
# 3. hold_capacity_per_hour
# ---------------------------------------------------------------------------


def test_hold_capacity_zero_immediately_overflows_preserving_matched_rules() -> None:
    sid = "S-HCAP-0"
    hold_rule = _rule(
        "R-HOLD-0",
        when={"fact": "event.amount", "op": "gte", "value": 1000},
        decision="HOLD",
        reason="MULE_ACTIVITY",
    )
    compiler = StaticTestCompiler(_make_ruleset(hold_rule))
    with _client_ctx(compiler) as client:
        _post(
            client,
            make_session_start(
                sid,
                hold_capacity_per_hour=0,
                accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}],
            ),
        )
        _, body = _post(client, make_transfer(sid, 2, BASE_TS, amount=2500))
        assert body["decision"] == "APPROVE"
        assert body["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
        assert body["matched_rules"] == ["R-HOLD-0"]
        assert body["actions"] == []
        assert body["balance_after"] == 7500


def test_hold_capacity_one_allows_first_and_overflows_second() -> None:
    sid = "S-HCAP-1"
    hold_rule = _rule(
        "R-HOLD-1",
        when={"fact": "event.amount", "op": "gte", "value": 1000},
        decision="HOLD",
        reason="SOCIAL_ENGINEERING_SCAM",
    )
    compiler = StaticTestCompiler(_make_ruleset(hold_rule))
    with _client_ctx(compiler) as client:
        _post(
            client,
            make_session_start(
                sid,
                hold_capacity_per_hour=1,
                accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}],
            ),
        )
        _, b1 = _post(client, make_transfer(sid, 2, "2026-12-10T22:05:00+06:00", amount=2000))
        assert b1["decision"] == "HOLD"
        assert b1["reason_codes"] == ["SOCIAL_ENGINEERING_SCAM"]
        assert b1["matched_rules"] == ["R-HOLD-1"]

        _, b2 = _post(client, make_transfer(sid, 3, "2026-12-10T22:45:00+06:00", amount=2000))
        assert b2["decision"] == "APPROVE"
        assert b2["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
        assert b2["matched_rules"] == ["R-HOLD-1"]
        assert b2["balance_after"] == 6000


def test_hold_capacity_exact_cap_and_multi_rule_matched_rules_preserved() -> None:
    sid = "S-HCAP-EXACT-MULTI"
    r1 = _rule(
        "R-H1",
        priority=10,
        when={"fact": "event.amount", "op": "gte", "value": 1000},
        decision="HOLD",
        reason="MULE_ACTIVITY",
        stop=False,
    )
    r2 = _rule(
        "R-H2",
        priority=20,
        when={"fact": "event.amount", "op": "gte", "value": 1000},
        decision="HOLD",
        reason="CARD_TESTING",
        stop=False,
    )
    compiler = StaticTestCompiler(_make_ruleset(r1, r2))
    with _client_ctx(compiler) as client:
        _post(
            client,
            make_session_start(
                sid,
                hold_capacity_per_hour=3,
                accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 50000}],
            ),
        )
        for seq in (2, 3, 4):
            _, b = _post(client, make_transfer(sid, seq, BASE_TS, amount=1000))
            assert b["decision"] == "HOLD"
            assert b["reason_codes"] == ["MULE_ACTIVITY", "CARD_TESTING"]
            assert b["matched_rules"] == ["R-H1", "R-H2"]

        # 4th HOLD overflows: reason_codes becomes ["HOLD_CAPACITY_EXCEEDED"], matched_rules kept
        _, b4 = _post(client, make_transfer(sid, 5, BASE_TS, amount=1000))
        assert b4["decision"] == "APPROVE"
        assert b4["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
        assert b4["matched_rules"] == ["R-H1", "R-H2"]
        assert b4["balance_after"] == 46000


@pytest.mark.parametrize("verdict", ["FRAUD", "LEGIT"])
def test_hold_capacity_never_returned_by_verdict_and_overflow_consumes_none(
    verdict: str,
) -> None:
    sid = f"S-HCAP-VERDICT-{verdict}"
    hold_rule = _rule(
        "R-HOLD",
        when={"fact": "event.amount", "op": "gte", "value": 1000},
        decision="HOLD",
        reason="MULE_ACTIVITY",
    )
    compiler = StaticTestCompiler(_make_ruleset(hold_rule))
    with _client_ctx(compiler) as client:
        _post(
            client,
            make_session_start(
                sid,
                hold_capacity_per_hour=1,
                accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 20000}],
            ),
        )
        # 1st HOLD consumes capacity 1/1
        _, b1 = _post(client, make_transfer(sid, 2, "2026-12-10T22:01:00+06:00", amount=1000))
        assert b1["decision"] == "HOLD"

        # 2nd HOLD overflows (does NOT consume capacity)
        _, b2 = _post(client, make_transfer(sid, 3, "2026-12-10T22:02:00+06:00", amount=1000))
        assert b2["decision"] == "APPROVE"
        assert b2["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]

        # Resolve 1st HOLD: money changes accordingly, but capacity slot is NOT freed
        _post(
            client,
            _make_verdict(sid, 4, ref_seq=2, verdict=verdict, ts="2026-12-10T22:03:00+06:00"),
        )

        # 3rd HOLD in same hour must still overflow
        _, b3 = _post(client, make_transfer(sid, 5, "2026-12-10T22:59:59+06:00", amount=1000))
        assert b3["decision"] == "APPROVE"
        assert b3["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]


def test_hold_capacity_dhaka_hour_boundary_2259_to_2300() -> None:
    sid = "S-HCAP-2259-2300"
    hold_rule = _rule(
        "R-HOLD",
        when={"fact": "event.amount", "op": "gte", "value": 1000},
        decision="HOLD",
        reason="MULE_ACTIVITY",
    )
    compiler = StaticTestCompiler(_make_ruleset(hold_rule))
    with _client_ctx(compiler) as client:
        _post(
            client,
            make_session_start(
                sid,
                hold_capacity_per_hour=1,
                accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 20000}],
            ),
        )
        _, b1 = _post(client, make_transfer(sid, 2, "2026-12-10T22:59:59+06:00", amount=1000))
        assert b1["decision"] == "HOLD"

        # 1 second later -> new Dhaka hour 23 -> fresh capacity
        _, b2 = _post(client, make_transfer(sid, 3, "2026-12-10T23:00:00+06:00", amount=1000))
        assert b2["decision"] == "HOLD"

        # Same hour 23 overflows
        _, b3 = _post(client, make_transfer(sid, 4, "2026-12-10T23:30:00+06:00", amount=1000))
        assert b3["decision"] == "APPROVE"
        assert b3["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]


def test_hold_capacity_dhaka_midnight_boundary_2359_to_0000() -> None:
    sid = "S-HCAP-MIDNIGHT"
    hold_rule = _rule(
        "R-HOLD",
        when={"fact": "event.amount", "op": "gte", "value": 1000},
        decision="HOLD",
        reason="MULE_ACTIVITY",
    )
    compiler = StaticTestCompiler(_make_ruleset(hold_rule))
    with _client_ctx(compiler) as client:
        _post(
            client,
            make_session_start(
                sid,
                hold_capacity_per_hour=1,
                accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 20000}],
            ),
        )
        _, b1 = _post(client, make_transfer(sid, 2, "2026-12-10T23:59:59+06:00", amount=1000))
        assert b1["decision"] == "HOLD"

        _, b2 = _post(client, make_transfer(sid, 3, "2026-12-11T00:00:00+06:00", amount=1000))
        assert b2["decision"] == "HOLD"


def test_hold_capacity_utc_timestamps_bucketed_by_dhaka_hour() -> None:
    sid = "S-HCAP-UTC-DHAKA"
    hold_rule = _rule(
        "R-HOLD",
        when={"fact": "event.amount", "op": "gte", "value": 1000},
        decision="HOLD",
        reason="MULE_ACTIVITY",
    )
    compiler = StaticTestCompiler(_make_ruleset(hold_rule))
    with _client_ctx(compiler) as client:
        _post(
            client,
            make_session_start(
                sid,
                hold_capacity_per_hour=1,
                accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 20000}],
            ),
        )
        # 17:10:00Z == 23:10:00+06:00 (Dhaka hour 23)
        _, b1 = _post(client, make_transfer(sid, 2, "2026-12-10T17:10:00Z", amount=1000))
        assert b1["decision"] == "HOLD"

        # 17:59:59Z == 23:59:59+06:00 (still Dhaka hour 23 -> overflow)
        _, b2 = _post(client, make_transfer(sid, 3, "2026-12-10T17:59:59Z", amount=1000))
        assert b2["decision"] == "APPROVE"
        assert b2["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]

        # 18:00:00Z == 2026-12-11T00:00:00+06:00 (Dhaka hour 00 -> fresh slot)
        _, b3 = _post(client, make_transfer(sid, 4, "2026-12-10T18:00:00Z", amount=1000))
        assert b3["decision"] == "HOLD"


def test_hold_capacity_shared_across_accounts_and_decline_does_not_consume() -> None:
    sid = "S-HCAP-SHARED"
    hold_rule = _rule(
        "R-HOLD",
        priority=10,
        when={"fact": "event.amount", "op": "gte", "value": 1000},
        decision="HOLD",
        reason="MULE_ACTIVITY",
        stop=False,
    )
    decline_rule = _rule(
        "R-DECLINE-HUGE",
        priority=20,
        when={"fact": "event.amount", "op": "gte", "value": 20000},
        decision="DECLINE",
        reason="ACCOUNT_TAKEOVER",
        stop=False,
    )
    compiler = StaticTestCompiler(_make_ruleset(hold_rule, decline_rule))
    with _client_ctx(compiler) as client:
        _post(
            client,
            make_session_start(
                sid,
                hold_capacity_per_hour=1,
                accounts=[
                    {"account_id": "A-1", "customer_id": "C-1", "balance": 50000},
                    {"account_id": "A-2", "customer_id": "C-2", "balance": 50000},
                ],
            ),
        )
        # Matches both HOLD and DECLINE -> final decision DECLINE -> must NOT consume hold cap
        _, b1 = _post(client, make_transfer(sid, 2, BASE_TS, account_id="A-1", amount=25000))
        assert b1["decision"] == "DECLINE"

        # A-1 takes the single HOLD slot
        _, b2 = _post(client, make_transfer(sid, 3, BASE_TS, account_id="A-1", amount=2000))
        assert b2["decision"] == "HOLD"

        # A-2 in same session & hour overflows because capacity is session-wide
        _, b3 = _post(
            client,
            make_transfer(
                sid,
                4,
                "2026-12-10T22:15:00+06:00",
                account_id="A-2",
                customer=make_customer("C-2"),
                amount=2000,
            ),
        )
        assert b3["decision"] == "APPROVE"
        assert b3["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]


# ---------------------------------------------------------------------------
# 4. INTERNAL transfers
# ---------------------------------------------------------------------------


def test_internal_transfer_immediate_credit_on_approve() -> None:
    sid = "S-INT-APPROVE"
    compiler = StaticTestCompiler(_make_ruleset())
    with _client_ctx(compiler) as client:
        _post(
            client,
            make_session_start(
                sid,
                accounts=[
                    {"account_id": "A-1", "customer_id": "C-1", "balance": 10000},
                    {"account_id": "A-2", "customer_id": "C-2", "balance": 0},
                ],
            ),
        )
        _, b1 = _post(
            client,
            make_transfer(
                sid, 2, BASE_TS, account_id="A-1", amount=6000, rail="INTERNAL", cp_account_id="A-2"
            ),
        )
        assert b1["decision"] == "APPROVE"
        assert b1["balance_after"] == 4000

        # A-2 immediately spends all 6000
        _, b2 = _post(
            client,
            make_transfer(
                sid,
                3,
                BASE_TS,
                account_id="A-2",
                customer=make_customer("C-2"),
                amount=6000,
                rail="NPSB",
                cp_account_id="X-EXT",
            ),
        )
        assert b2["decision"] == "APPROVE"
        assert b2["balance_after"] == 0


def test_internal_transfer_immediate_credit_on_hold_capacity_exceeded() -> None:
    sid = "S-INT-HCAP-EXCEEDED"
    hold_rule = _rule(
        "R-HOLD",
        when={"fact": "event.amount", "op": "gte", "value": 5000},
        decision="HOLD",
        reason="MULE_ACTIVITY",
    )
    compiler = StaticTestCompiler(_make_ruleset(hold_rule))
    with _client_ctx(compiler) as client:
        _post(
            client,
            make_session_start(
                sid,
                hold_capacity_per_hour=0,
                accounts=[
                    {"account_id": "A-1", "customer_id": "C-1", "balance": 10000},
                    {"account_id": "A-2", "customer_id": "C-2", "balance": 0},
                ],
            ),
        )
        _, b1 = _post(
            client,
            make_transfer(
                sid, 2, BASE_TS, account_id="A-1", amount=6000, rail="INTERNAL", cp_account_id="A-2"
            ),
        )
        assert b1["decision"] == "APPROVE"
        assert b1["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
        assert b1["balance_after"] == 4000

        # Because overflow converts HOLD -> APPROVE, A-2 is immediately credited
        _, b2 = _post(
            client,
            make_transfer(
                sid,
                3,
                BASE_TS,
                account_id="A-2",
                customer=make_customer("C-2"),
                amount=6000,
                rail="NPSB",
                cp_account_id="X-EXT",
            ),
        )
        assert b2["decision"] == "APPROVE"
        assert b2["balance_after"] == 0


def test_internal_transfer_delayed_credit_on_hold_then_legit() -> None:
    sid = "S-INT-HOLD-LEGIT"
    hold_rule = _rule(
        "R-HOLD",
        when={"fact": "event.amount", "op": "gte", "value": 5000},
        decision="HOLD",
        reason="MULE_ACTIVITY",
    )
    compiler = StaticTestCompiler(_make_ruleset(hold_rule))
    with _client_ctx(compiler) as client:
        _post(
            client,
            make_session_start(
                sid,
                accounts=[
                    {"account_id": "A-1", "customer_id": "C-1", "balance": 10000},
                    {"account_id": "A-2", "customer_id": "C-2", "balance": 100},
                ],
            ),
        )
        _, b1 = _post(
            client,
            make_transfer(
                sid, 2, BASE_TS, account_id="A-1", amount=5000, rail="INTERNAL", cp_account_id="A-2"
            ),
        )
        assert b1["decision"] == "HOLD"
        assert b1["balance_after"] == 5000

        # Receiver does NOT have funds yet while HOLD is open
        _, b2 = _post(
            client,
            make_transfer(
                sid,
                3,
                BASE_TS,
                account_id="A-2",
                customer=make_customer("C-2"),
                amount=5000,
                rail="NPSB",
                cp_account_id="X-EXT",
            ),
        )
        assert b2["reason_codes"] == ["INSUFFICIENT_FUNDS"]
        assert b2["balance_after"] == 100

        # LEGIT verdict credits receiver
        _post(client, _make_verdict(sid, 4, ref_seq=2, verdict="LEGIT"))
        _, b3 = _post(
            client,
            make_transfer(
                sid,
                5,
                BASE_TS,
                account_id="A-2",
                customer=make_customer("C-2"),
                amount=4900,
                rail="NPSB",
                cp_account_id="X-EXT",
            ),
        )
        assert b3["decision"] == "APPROVE"
        assert b3["balance_after"] == 200


def test_internal_transfer_no_credit_on_hold_then_fraud() -> None:
    sid = "S-INT-HOLD-FRAUD"
    hold_rule = _rule(
        "R-HOLD",
        when={"fact": "event.amount", "op": "gte", "value": 5000},
        decision="HOLD",
        reason="MULE_ACTIVITY",
    )
    compiler = StaticTestCompiler(_make_ruleset(hold_rule))
    with _client_ctx(compiler) as client:
        _post(
            client,
            make_session_start(
                sid,
                accounts=[
                    {"account_id": "A-1", "customer_id": "C-1", "balance": 10000},
                    {"account_id": "A-2", "customer_id": "C-2", "balance": 500},
                ],
            ),
        )
        _, b1 = _post(
            client,
            make_transfer(
                sid, 2, BASE_TS, account_id="A-1", amount=5000, rail="INTERNAL", cp_account_id="A-2"
            ),
        )
        assert b1["decision"] == "HOLD"
        assert b1["balance_after"] == 5000

        _post(client, _make_verdict(sid, 3, ref_seq=2, verdict="FRAUD"))

        # Receiver still only has 500
        _, b2 = _post(
            client,
            make_transfer(
                sid,
                4,
                BASE_TS,
                account_id="A-2",
                customer=make_customer("C-2"),
                amount=501,
                rail="NPSB",
                cp_account_id="X-EXT",
            ),
        )
        assert b2["reason_codes"] == ["INSUFFICIENT_FUNDS"]
        assert b2["balance_after"] == 500

        # Sender got all 5000 back -> can spend 4999 + 4999
        _, b3 = _post(client, make_transfer(sid, 5, BASE_TS, account_id="A-1", amount=4999))
        assert b3["decision"] == "APPROVE"
        assert b3["balance_after"] == 5001


def test_internal_transfer_into_frozen_receiving_account_credits_while_remaining_frozen() -> None:
    sid = "S-INT-TO-FROZEN"
    freeze_a2 = _rule(
        "R-FREEZE-A2",
        when={"fact": "event.account_id", "op": "eq", "value": "A-2"},
        decision="DECLINE",
        reason="ACCOUNT_TAKEOVER",
        freeze=True,
    )
    compiler = StaticTestCompiler(_make_ruleset(freeze_a2))
    with _client_ctx(compiler) as client:
        _post(
            client,
            make_session_start(
                sid,
                accounts=[
                    {"account_id": "A-1", "customer_id": "C-1", "balance": 10000},
                    {"account_id": "A-2", "customer_id": "C-2", "balance": 1000},
                ],
            ),
        )
        # Freeze A-2
        _, f = _post(
            client,
            make_transfer(
                sid, 2, BASE_TS, account_id="A-2", customer=make_customer("C-2"), amount=100
            ),
        )
        assert f["actions"] == [{"type": "FREEZE", "account_id": "A-2"}]

        # A-1 -> A-2 INTERNAL succeeds and credits frozen A-2
        _, t = _post(
            client,
            make_transfer(
                sid, 3, BASE_TS, account_id="A-1", amount=4000, rail="INTERNAL", cp_account_id="A-2"
            ),
        )
        assert t["decision"] == "APPROVE"
        assert t["balance_after"] == 6000

        # A-2 remains frozen, and its balance_after reflects the 4000 credit (1000 + 4000)
        _, p = _post(
            client,
            make_transfer(
                sid, 4, BASE_TS, account_id="A-2", customer=make_customer("C-2"), amount=100
            ),
        )
        assert p["decision"] == "DECLINE"
        assert p["reason_codes"] == ["ACCOUNT_FROZEN"]
        assert p["balance_after"] == 5000


def test_internal_transfer_multi_hop_chain_a1_to_a2_to_a3() -> None:
    sid = "S-INT-CHAIN"
    compiler = StaticTestCompiler(_make_ruleset())
    with _client_ctx(compiler) as client:
        _post(
            client,
            make_session_start(
                sid,
                accounts=[
                    {"account_id": "A-1", "customer_id": "C-1", "balance": 10000},
                    {"account_id": "A-2", "customer_id": "C-2", "balance": 0},
                    {"account_id": "A-3", "customer_id": "C-3", "balance": 0},
                ],
            ),
        )
        _, t1 = _post(
            client,
            make_transfer(
                sid, 2, BASE_TS, account_id="A-1", amount=5500, rail="INTERNAL", cp_account_id="A-2"
            ),
        )
        assert t1["decision"] == "APPROVE"
        assert t1["balance_after"] == 4500

        _, t2 = _post(
            client,
            make_transfer(
                sid,
                3,
                BASE_TS,
                account_id="A-2",
                customer=make_customer("C-2"),
                amount=5500,
                rail="INTERNAL",
                cp_account_id="A-3",
            ),
        )
        assert t2["decision"] == "APPROVE"
        assert t2["balance_after"] == 0

        _, t3 = _post(
            client,
            make_transfer(
                sid,
                4,
                BASE_TS,
                account_id="A-3",
                customer=make_customer("C-3"),
                amount=5500,
                rail="NPSB",
                cp_account_id="X-EXT",
            ),
        )
        assert t3["decision"] == "APPROVE"
        assert t3["balance_after"] == 0


def test_internal_self_transfer_on_approve_and_decline() -> None:
    sid = "S-INT-SELF-APP-DEC"
    decline_rule = _rule(
        "R-DEC",
        when={"fact": "event.amount", "op": "eq", "value": 3000},
        decision="DECLINE",
        reason="SOCIAL_ENGINEERING_SCAM",
    )
    compiler = StaticTestCompiler(_make_ruleset(decline_rule))
    with _client_ctx(compiler) as client:
        _post(
            client,
            make_session_start(
                sid,
                accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}],
            ),
        )
        # Self-transfer exceeding balance still hits Step 3 INSUFFICIENT_FUNDS
        _, nsf = _post(
            client,
            make_transfer(
                sid, 2, BASE_TS, account_id="A-1", amount=10001, rail="INTERNAL", cp_account_id="A-1"
            ),
        )
        assert nsf["reason_codes"] == ["INSUFFICIENT_FUNDS"]
        assert nsf["balance_after"] == 10000

        # APPROVE self-transfer leaves net balance unchanged
        _, app = _post(
            client,
            make_transfer(
                sid, 3, BASE_TS, account_id="A-1", amount=4000, rail="INTERNAL", cp_account_id="A-1"
            ),
        )
        assert app["decision"] == "APPROVE"
        assert app["balance_after"] == 10000

        # DECLINE self-transfer leaves balance unchanged
        _, dec = _post(
            client,
            make_transfer(
                sid, 4, BASE_TS, account_id="A-1", amount=3000, rail="INTERNAL", cp_account_id="A-1"
            ),
        )
        assert dec["decision"] == "DECLINE"
        assert dec["balance_after"] == 10000


def test_internal_self_transfer_hold_reserves_then_releases_on_fraud_and_legit() -> None:
    sid = "S-INT-SELF-HOLD"
    hold_rule = _rule(
        "R-HOLD",
        when={
            "all": [
                {"fact": "event.rail", "op": "eq", "value": "INTERNAL"},
                {"fact": "event.amount", "op": "gte", "value": 6000},
            ]
        },
        decision="HOLD",
        reason="MULE_ACTIVITY",
    )
    compiler = StaticTestCompiler(_make_ruleset(hold_rule))
    with _client_ctx(compiler) as client:
        _post(
            client,
            make_session_start(
                sid,
                accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}],
            ),
        )
        # 1st self-HOLD locks 6000 -> 4000 available
        _, h1 = _post(
            client,
            make_transfer(
                sid, 2, BASE_TS, account_id="A-1", amount=6000, rail="INTERNAL", cp_account_id="A-1"
            ),
        )
        assert h1["decision"] == "HOLD"
        assert h1["balance_after"] == 4000

        _, nsf = _post(client, make_transfer(sid, 3, BASE_TS, account_id="A-1", amount=4001))
        assert nsf["reason_codes"] == ["INSUFFICIENT_FUNDS"]

        # FRAUD releases back to A-1 (10000)
        _post(client, _make_verdict(sid, 4, ref_seq=2, verdict="FRAUD"))
        _, ok1 = _post(client, make_transfer(sid, 5, BASE_TS, account_id="A-1", amount=1000))
        assert ok1["balance_after"] == 9000

        # 2nd self-HOLD locks 6000 -> 3000 available; LEGIT captures to receiver A-1 -> 9000
        _, h2 = _post(
            client,
            make_transfer(
                sid, 6, BASE_TS, account_id="A-1", amount=6000, rail="INTERNAL", cp_account_id="A-1"
            ),
        )
        assert h2["decision"] == "HOLD"
        assert h2["balance_after"] == 3000

        _post(client, _make_verdict(sid, 7, ref_seq=6, verdict="LEGIT"))
        _, ok2 = _post(client, make_transfer(sid, 8, BASE_TS, account_id="A-1", amount=5000))
        assert ok2["decision"] == "APPROVE"
        assert ok2["balance_after"] == 4000


# ---------------------------------------------------------------------------
# 5. ANALYST_VERDICT stress
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "prior_outcome",
    ["APPROVE", "DECLINE", "ACCOUNT_FROZEN", "INSUFFICIENT_FUNDS"],
)
def test_fraud_verdict_on_any_transfer_sets_confirmed_fraud(
    prior_outcome: str,
) -> None:
    sid = f"S-VERDICT-CF-{prior_outcome}"
    r_confirmed = _rule(
        "R-CF",
        priority=10,
        when={"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True},
        decision="DECLINE",
        reason="MULE_ACTIVITY",
        stop=True,
    )
    r_dec = _rule(
        "R-DEC",
        priority=20,
        when={"fact": "event.amount", "op": "eq", "value": 2222},
        decision="DECLINE",
        reason="ACCOUNT_TAKEOVER",
        freeze=False,
    )
    r_freeze = _rule(
        "R-FRZ",
        priority=25,
        when={"fact": "event.amount", "op": "eq", "value": 3333},
        decision="DECLINE",
        reason="ACCOUNT_TAKEOVER",
        freeze=True,
    )
    compiler = StaticTestCompiler(_make_ruleset(r_confirmed, r_dec, r_freeze))
    with _client_ctx(compiler) as client:
        _post(
            client,
            make_session_start(
                sid,
                accounts=[
                    {"account_id": "A-1", "customer_id": "C-1", "balance": 5000},
                    {"account_id": "A-2", "customer_id": "C-2", "balance": 5000},
                ],
            ),
        )
        seq = 2
        if prior_outcome == "ACCOUNT_FROZEN":
            _, f = _post(client, make_transfer(sid, seq, BASE_TS, account_id="A-1", amount=3333))
            assert f["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]
            seq += 1
            amt = 500
        elif prior_outcome == "DECLINE":
            amt = 2222
        elif prior_outcome == "INSUFFICIENT_FUNDS":
            amt = 9999
        else:
            amt = 500

        target_payee = f"X-{prior_outcome}"
        _, res = _post(
            client,
            make_transfer(
                sid, seq, BASE_TS, account_id="A-1", amount=amt, cp_account_id=target_payee
            ),
        )
        if prior_outcome in ("APPROVE", "DECLINE"):
            assert res["decision"] == prior_outcome
        else:
            assert res["reason_codes"] == [prior_outcome]
        ref_seq = seq
        seq += 1

        # FRAUD verdict marks target_payee as confirmed_fraud
        _, v = _post(client, _make_verdict(sid, seq, ref_seq=ref_seq, verdict="FRAUD"))
        assert v["decision"] == "ACK"
        seq += 1

        # Next TRANSFER from A-2 to target_payee sees counterparty.confirmed_fraud == True
        _, probe = _post(
            client,
            make_transfer(
                sid,
                seq,
                BASE_TS,
                account_id="A-2",
                customer=make_customer("C-2"),
                amount=100,
                cp_account_id=target_payee,
            ),
        )
        assert probe["decision"] == "DECLINE"
        assert probe["matched_rules"] == ["R-CF"]
        assert probe["facts"]["counterparty.confirmed_fraud"] is True


def test_fraud_verdict_on_mfs_cashout_does_not_pollute_confirmed_fraud() -> None:
    sid = "S-VERDICT-MFS-NOPOLLUTE"
    r_cf = _rule(
        "R-CF",
        when={"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True},
        decision="DECLINE",
        reason="MULE_ACTIVITY",
    )
    compiler = StaticTestCompiler(_make_ruleset(r_cf))
    with _client_ctx(compiler) as client:
        _post(
            client,
            make_session_start(
                sid,
                accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}],
            ),
        )
        # Use agent_id identical to future transfer counterparty account_id ("X-COLLIDE")
        _, mfs = _post(
            client,
            _make_mfs_cashout(sid, 2, BASE_TS, amount=1000, agent_id="X-COLLIDE"),
        )
        assert mfs["decision"] == "APPROVE"

        _, v = _post(client, _make_verdict(sid, 3, ref_seq=2, verdict="FRAUD"))
        assert v["decision"] == "ACK"

        _, xfer = _post(
            client,
            make_transfer(sid, 4, BASE_TS, amount=500, cp_account_id="X-COLLIDE"),
        )
        assert xfer["decision"] == "APPROVE"
        assert xfer["matched_rules"] == []
        assert xfer["facts"]["counterparty.confirmed_fraud"] is False


@pytest.mark.parametrize(
    ("verdicts", "expected_sender_avail", "expected_recv_avail"),
    [
        (["FRAUD", "LEGIT"], 10000, 0),
        (["LEGIT", "FRAUD"], 4000, 6000),
        (["LEGIT", "LEGIT"], 4000, 6000),
        (["FRAUD", "FRAUD"], 10000, 0),
    ],
    ids=["fraud_then_legit", "legit_then_fraud", "double_legit", "double_fraud"],
)
def test_repeated_and_conflicting_verdicts_no_double_money_effect(
    verdicts: list[str],
    expected_sender_avail: int,
    expected_recv_avail: int,
) -> None:
    sid = f"S-VERDICT-REP-{'-'.join(verdicts)}"
    hold_rule = _rule(
        "R-HOLD",
        when={
            "all": [
                {"fact": "event.rail", "op": "eq", "value": "INTERNAL"},
                {"fact": "event.amount", "op": "gte", "value": 6000},
            ]
        },
        decision="HOLD",
        reason="MULE_ACTIVITY",
    )
    compiler = StaticTestCompiler(_make_ruleset(hold_rule))
    with _client_ctx(compiler) as client:
        _post(
            client,
            make_session_start(
                sid,
                accounts=[
                    {"account_id": "A-1", "customer_id": "C-1", "balance": 10000},
                    {"account_id": "A-2", "customer_id": "C-2", "balance": 0},
                ],
            ),
        )
        _, h = _post(
            client,
            make_transfer(
                sid, 2, BASE_TS, account_id="A-1", amount=6000, rail="INTERNAL", cp_account_id="A-2"
            ),
        )
        assert h["decision"] == "HOLD"

        _, v1 = _post(client, _make_verdict(sid, 3, ref_seq=2, verdict=verdicts[0]))
        _, v2 = _post(client, _make_verdict(sid, 4, ref_seq=2, verdict=verdicts[1]))
        assert v1["decision"] == "ACK"
        assert v2["decision"] == "ACK"

        # Probe sender exact balance (NPSB does not trigger INTERNAL R-HOLD)
        _, s_over = _post(
            client,
            make_transfer(sid, 5, BASE_TS, account_id="A-1", amount=expected_sender_avail + 1),
        )
        assert s_over["reason_codes"] == ["INSUFFICIENT_FUNDS"]
        assert s_over["balance_after"] == expected_sender_avail

        _, s_exact = _post(
            client,
            make_transfer(sid, 6, BASE_TS, account_id="A-1", amount=expected_sender_avail),
        )
        assert s_exact["decision"] == "APPROVE"
        assert s_exact["balance_after"] == 0

        # Probe receiver exact balance
        _, r_over = _post(
            client,
            make_transfer(
                sid,
                7,
                BASE_TS,
                account_id="A-2",
                customer=make_customer("C-2"),
                amount=expected_recv_avail + 1,
            ),
        )
        assert r_over["reason_codes"] == ["INSUFFICIENT_FUNDS"]
        assert r_over["balance_after"] == expected_recv_avail

        if expected_recv_avail > 0:
            _, r_exact = _post(
                client,
                make_transfer(
                    sid,
                    8,
                    BASE_TS,
                    account_id="A-2",
                    customer=make_customer("C-2"),
                    amount=expected_recv_avail,
                ),
            )
            assert r_exact["decision"] == "APPROVE"
            assert r_exact["balance_after"] == 0


def test_verdict_on_non_money_future_and_dropped_ref_seq_safely_acks() -> None:
    sid = "S-VERDICT-SAFE-ACKS"
    compiler = StaticTestCompiler(_make_ruleset())
    with _client_ctx(compiler) as client:
        _post(
            client,
            make_session_start(
                sid,
                gap_timeout_ms=60,
                accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}],
            ),
        )
        # Skip seq=2 so it times out and gets dropped; seq=3 LOGIN arrives and waits 60ms
        st, login_body = _post(client, _make_login(sid, 3, BASE_TS))
        assert st == 200
        assert login_body["decision"] == "ACK"

        # Verdict on SESSION_START (seq=1), LOGIN (seq=3), dropped seq=2, future seq=999, and self-verdict
        for seq, ref_seq in [(4, 1), (5, 3), (6, 2), (7, 999), (8, 4)]:
            st, body = _post(client, _make_verdict(sid, seq, ref_seq=ref_seq, verdict="FRAUD"))
            assert st == 200
            assert body == {
                "decision": "ACK",
                "reason_codes": ["NONE"],
                "matched_rules": [],
                "actions": [],
            }

        # Account balance untouched
        _, t = _post(client, make_transfer(sid, 9, BASE_TS, amount=10000))
        assert t["decision"] == "APPROVE"
        assert t["balance_after"] == 0


# ---------------------------------------------------------------------------
# 6. 422 COMPILATION_FAILED & compiler runtime exceptions
# ---------------------------------------------------------------------------


def test_422_session_start_compilation_error_keeps_session_alive_with_fallback() -> None:
    sid = "S-422-START"
    compiler = StaticTestCompiler(CompilationError("bad initial NL rule"))
    with _client_ctx(compiler) as client:
        start_ev = make_session_start(
            sid,
            default_decision="HOLD",
            default_reason="MULE_ACTIVITY",
        )
        st, body = _post(client, start_ev)
        assert st == 422
        assert body == {"error": "COMPILATION_FAILED"}

        # Idempotent retry of seq=1 returns cached 422; mismatched payload returns 409
        st_dup, body_dup = _post(client, start_ev)
        assert st_dup == 422
        assert body_dup == {"error": "COMPILATION_FAILED"}

        bad_dup = make_session_start(sid, hold_capacity_per_hour=99)
        st_mis, body_mis = _post(client, bad_dup)
        assert st_mis == 409
        assert body_mis == {"error": "PAYLOAD_MISMATCH"}

        # Session stays alive with fallback default-only ruleset (HOLD / MULE_ACTIVITY)
        st2, b2 = _post(client, make_transfer(sid, 2, BASE_TS, amount=1000))
        assert st2 == 200
        assert b2["decision"] == "HOLD"
        assert b2["reason_codes"] == ["MULE_ACTIVITY"]
        assert b2["matched_rules"] == []
        assert b2["balance_after"] == 99000


def test_422_rules_update_compilation_error_preserves_previous_ruleset() -> None:
    sid = "S-422-UPDATE"
    r_hold = _rule(
        "R-KEEP",
        when={"fact": "event.amount", "op": "gte", "value": 5000},
        decision="HOLD",
        reason="SOCIAL_ENGINEERING_SCAM",
    )
    compiler = StaticTestCompiler(
        initial=_make_ruleset(r_hold),
        updates=[CompilationError("broken update")],
    )
    with _client_ctx(compiler) as client:
        st, _ = _post(client, make_session_start(sid))
        assert st == 200

        st_upd, b_upd = _post(client, _make_rules_update(sid, 2))
        assert st_upd == 422
        assert b_upd == {"error": "COMPILATION_FAILED"}

        # seq=2 was consumed; seq=3 runs against previous ruleset R-KEEP
        st3, b3 = _post(client, make_transfer(sid, 3, BASE_TS, amount=5000))
        assert st3 == 200
        assert b3["decision"] == "HOLD"
        assert b3["reason_codes"] == ["SOCIAL_ENGINEERING_SCAM"]
        assert b3["matched_rules"] == ["R-KEEP"]


@pytest.mark.parametrize("exc_cls", [RuntimeError, TimeoutError])
def test_422_unexpected_compiler_exception_on_session_start_no_deadlock(
    exc_cls: type[Exception],
) -> None:
    sid = f"S-422-EXC-START-{exc_cls.__name__}"
    compiler = _DelayedCompiler(exc_cls("boom"), delay_s=0.02)

    async def _run() -> None:
        app = create_app(compiler=compiler)
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                start_ev = make_session_start(
                    sid,
                    default_decision="DECLINE",
                    default_reason="DORMANT_REACTIVATION",
                )
                r1 = await client.post("/decide", json=start_ev)
                assert r1.status_code == 422
                assert r1.json() == {"error": "COMPILATION_FAILED"}

                r2 = await client.post("/decide", json=make_transfer(sid, 2, BASE_TS, amount=100))
                assert r2.status_code == 200
                b2 = r2.json()
                assert b2["decision"] == "DECLINE"
                assert b2["reason_codes"] == ["DORMANT_REACTIVATION"]
                assert b2["matched_rules"] == []
        finally:
            app.state.engine.close()

    asyncio.run(_run())


@pytest.mark.parametrize("exc_cls", [RuntimeError, TimeoutError])
def test_422_unexpected_compiler_exception_on_rules_update_concurrent_no_deadlock(
    exc_cls: type[Exception],
) -> None:
    sid = f"S-422-EXC-UPD-{exc_cls.__name__}"
    r_hold = _rule(
        "R-PREV",
        when={"fact": "event.amount", "op": "gte", "value": 3000},
        decision="HOLD",
        reason="ACCOUNT_TAKEOVER",
    )
    compiler = _DelayedCompiler(
        initial=_make_ruleset(r_hold),
        updates=[exc_cls("compiler crashed")],
        delay_s=0.02,
    )

    async def _run() -> None:
        app = create_app(compiler=compiler)
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                r1 = await client.post("/decide", json=make_session_start(sid))
                assert r1.status_code == 200

                # Concurrently submit RULES_UPDATE (seq=2) and TRANSFER (seq=3)
                r2, r3 = await asyncio.gather(
                    client.post("/decide", json=_make_rules_update(sid, 2)),
                    client.post("/decide", json=make_transfer(sid, 3, BASE_TS, amount=3000)),
                )
                assert r2.status_code == 422
                assert r2.json() == {"error": "COMPILATION_FAILED"}

                assert r3.status_code == 200
                b3 = r3.json()
                assert b3["decision"] == "HOLD"
                assert b3["reason_codes"] == ["ACCOUNT_TAKEOVER"]
                assert b3["matched_rules"] == ["R-PREV"]
        finally:
            app.state.engine.close()

    asyncio.run(_run())
