"""Adversarial stress tests for concurrency, OOO sequencing, gap timeouts, idempotency, and full-night simulations."""

from __future__ import annotations

import asyncio
import json
import random
from typing import Any

import httpx
import pytest

from night_watch.app import create_app
from night_watch.models import CompiledRule, CompiledRuleset, RuleOutcome
from night_watch.rule_compiler import CompilationError, RuleCompiler, build_night_0_initial_ruleset
from tests.helpers import StaticTestCompiler, make_customer, make_session_start, make_transfer


# ---------------------------------------------------------------------------
# Local test compilers & event builders
# ---------------------------------------------------------------------------


class DelayedSpyCompiler(RuleCompiler):
    """Async compiler with configurable delay and call counters for concurrency tests."""

    def __init__(
        self,
        initial: CompiledRuleset | Exception,
        updates: list[CompiledRuleset | Exception] | None = None,
        *,
        start_delay_s: float = 0.0,
        update_delay_s: float = 0.0,
    ) -> None:
        self._initial = initial
        self._updates = list(updates or [])
        self.start_delay_s = start_delay_s
        self.update_delay_s = update_delay_s
        self.start_calls = 0
        self.update_calls = 0

    async def compile_initial_ruleset(
        self, raw_ruleset: dict[str, Any]
    ) -> CompiledRuleset:
        self.start_calls += 1
        if self.start_delay_s > 0:
            await asyncio.sleep(self.start_delay_s)
        if isinstance(self._initial, Exception):
            raise self._initial
        return self._initial

    async def compile_ruleset_update(
        self,
        raw_ruleset: dict[str, Any],
        current_ruleset: CompiledRuleset,
    ) -> CompiledRuleset:
        self.update_calls += 1
        if self.update_delay_s > 0:
            await asyncio.sleep(self.update_delay_s)
        if not self._updates:
            return current_ruleset
        nxt = self._updates.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def _client(app: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    )


def _make_login(
    session_id: str,
    seq: int,
    ts: str,
    *,
    customer: dict[str, Any] | None = None,
    device_id: str = "D-1",
    geo: str = "Dhaka",
    success: bool = True,
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": seq,
        "type": "LOGIN",
        "ts": ts,
        "received_at": ts,
        "customer": customer or make_customer("C-1"),
        "device_id": device_id,
        "geo": geo,
        "success": success,
    }


def _make_sim_swap(
    session_id: str,
    seq: int,
    ts: str,
    *,
    customer: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": seq,
        "type": "SIM_SWAP",
        "ts": ts,
        "received_at": ts,
        "customer": customer or make_customer("C-1"),
    }


def _make_device_change(
    session_id: str,
    seq: int,
    ts: str,
    *,
    customer: dict[str, Any] | None = None,
    old_device_id: str = "D-1",
    new_device_id: str = "D-99",
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": seq,
        "type": "DEVICE_CHANGE",
        "ts": ts,
        "received_at": ts,
        "customer": customer or make_customer("C-1"),
        "old_device_id": old_device_id,
        "new_device_id": new_device_id,
    }


def _make_password_reset(
    session_id: str,
    seq: int,
    ts: str,
    *,
    customer: dict[str, Any] | None = None,
    device_id: str = "D-99",
    method: str = "SMS_OTP",
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": seq,
        "type": "PASSWORD_RESET",
        "ts": ts,
        "received_at": ts,
        "customer": customer or make_customer("C-1"),
        "device_id": device_id,
        "method": method,
    }


def _make_beneficiary_add(
    session_id: str,
    seq: int,
    ts: str,
    *,
    customer: dict[str, Any] | None = None,
    cp_account_id: str = "X-1",
    cp_bank: str = "Other Bank",
    cp_name: str = "Payee",
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": seq,
        "type": "BENEFICIARY_ADD",
        "ts": ts,
        "received_at": ts,
        "customer": customer or make_customer("C-1"),
        "beneficiary": {
            "account_id": cp_account_id,
            "bank": cp_bank,
            "name": cp_name,
        },
    }


def _make_mfs_cashout(
    session_id: str,
    seq: int,
    ts: str,
    *,
    account_id: str = "A-1",
    customer: dict[str, Any] | None = None,
    amount: int = 2000,
    agent_id: str = "AG-1",
    geo: str = "Dhaka",
    memo: str | None = None,
) -> dict[str, Any]:
    ev: dict[str, Any] = {
        "session_id": session_id,
        "seq": seq,
        "type": "MFS_CASHOUT",
        "ts": ts,
        "received_at": ts,
        "customer": customer or make_customer("C-1"),
        "account_id": account_id,
        "amount": amount,
        "agent_id": agent_id,
        "geo": geo,
    }
    if memo is not None:
        ev["memo"] = memo
    return ev


def _make_card_txn(
    session_id: str,
    seq: int,
    ts: str,
    *,
    account_id: str = "A-1",
    customer: dict[str, Any] | None = None,
    amount: int = 50,
    card_id: str = "CARD-1",
    merchant_id: str = "M-1",
    merchant_category: str = "ECOM",
    merchant_country: str = "US",
    entry_mode: str = "ONLINE",
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": seq,
        "type": "CARD_TXN",
        "ts": ts,
        "received_at": ts,
        "customer": customer or make_customer("C-1"),
        "account_id": account_id,
        "amount": amount,
        "card_id": card_id,
        "merchant": {
            "id": merchant_id,
            "category": merchant_category,
            "country": merchant_country,
        },
        "entry_mode": entry_mode,
    }


def _make_bill_pay(
    session_id: str,
    seq: int,
    ts: str,
    *,
    account_id: str = "A-1",
    customer: dict[str, Any] | None = None,
    amount: int = 500,
    biller_category: str = "UTILITY",
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": seq,
        "type": "BILL_PAY",
        "ts": ts,
        "received_at": ts,
        "customer": customer or make_customer("C-1"),
        "account_id": account_id,
        "amount": amount,
        "biller_category": biller_category,
    }


def _make_salary_credit(
    session_id: str,
    seq: int,
    ts: str,
    *,
    account_id: str = "A-1",
    customer: dict[str, Any] | None = None,
    amount: int = 25000,
    source: str = "ACME Corp",
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": seq,
        "type": "SALARY_CREDIT",
        "ts": ts,
        "received_at": ts,
        "customer": customer or make_customer("C-1"),
        "account_id": account_id,
        "amount": amount,
        "source": source,
    }


def _make_remittance_in(
    session_id: str,
    seq: int,
    ts: str,
    *,
    account_id: str = "A-1",
    customer: dict[str, Any] | None = None,
    amount: int = 40000,
    source_country: str = "UAE",
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": seq,
        "type": "REMITTANCE_IN",
        "ts": ts,
        "received_at": ts,
        "customer": customer or make_customer("C-1"),
        "account_id": account_id,
        "amount": amount,
        "source_country": source_country,
    }


def _make_verdict(
    session_id: str,
    seq: int,
    ts: str,
    *,
    ref_seq: int,
    verdict: str,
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


def _make_rules_update(
    session_id: str,
    seq: int,
    ts: str,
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


def _make_session_end(session_id: str, seq: int, ts: str) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": seq,
        "type": "SESSION_END",
        "ts": ts,
        "received_at": ts,
    }


def _reverse_keys_deep(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _reverse_keys_deep(v) for k, v in reversed(list(obj.items()))}
    if isinstance(obj, list):
        return [_reverse_keys_deep(v) for v in obj]
    return obj


# ===========================================================================
# 1. Adversarial OOO Permutations
# ===========================================================================


def test_ooo_reversed_wave_mixed_events_and_freeze() -> None:
    """Completely reversed wave seq=8..2 drains strictly in seq order, triggering R-ATO-02 freeze then ACCOUNT_FROZEN."""

    async def _run() -> None:
        app = create_app(compiler=StaticTestCompiler(initial=build_night_0_initial_ruleset()))
        try:
            async with _client(app) as client:
                sid = "S-REV-WAVE"
                r1 = await client.post(
                    "/decide",
                    json=make_session_start(
                        sid,
                        accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 100000}],
                        gap_timeout_ms=600,
                    ),
                )
                assert r1.status_code == 200

                events = [
                    _make_sim_swap(sid, 2, "2026-12-10T22:01:00+06:00"),
                    _make_login(sid, 3, "2026-12-10T22:02:00+06:00", success=False),
                    make_transfer(sid, 4, "2026-12-10T22:03:00+06:00", amount=10000, cp_account_id="X-KNOWN", first_seen="2026-01-01"),
                    _make_salary_credit(sid, 5, "2026-12-10T22:04:00+06:00", amount=20000),
                    _make_mfs_cashout(sid, 6, "2026-12-10T22:05:00+06:00", amount=5000),
                    make_transfer(sid, 7, "2026-12-10T22:06:00+06:00", amount=50000, cp_account_id="X-NEW", first_seen=None),
                    _make_mfs_cashout(sid, 8, "2026-12-10T22:07:00+06:00", amount=1000),
                ]

                async def _send(idx: int, ev: dict[str, Any]) -> httpx.Response:
                    await asyncio.sleep(idx * 0.005)
                    return await client.post("/decide", json=ev)

                reversed_events = list(reversed(events))
                resps = await asyncio.gather(*(_send(i, ev) for i, ev in enumerate(reversed_events)))
                by_seq = {ev["seq"]: r.json() for ev, r in zip(reversed_events, resps)}
                assert all(r.status_code == 200 for r in resps)

                assert by_seq[2]["decision"] == "ACK"
                assert by_seq[3]["decision"] == "ACK"
                assert by_seq[4]["decision"] == "APPROVE"
                assert by_seq[4]["balance_after"] == 90000
                assert by_seq[5]["balance_after"] == 110000
                assert by_seq[6]["balance_after"] == 105000
                assert by_seq[7]["decision"] == "DECLINE"
                assert by_seq[7]["reason_codes"] == ["ACCOUNT_TAKEOVER"]
                assert by_seq[7]["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]
                assert by_seq[7]["balance_after"] == 105000
                assert by_seq[8]["decision"] == "DECLINE"
                assert by_seq[8]["reason_codes"] == ["ACCOUNT_FROZEN"]
                assert by_seq[8]["balance_after"] == 105000
        finally:
            app.state.engine.close()

    asyncio.run(_run())


@pytest.mark.parametrize("seed", [7, 42, 1337])
def test_ooo_random_seeded_shuffles_match_inorder_golden(seed: int) -> None:
    """Random-seeded shuffles of a 12-event wave produce bit-identical responses to strictly sequential execution."""

    def _build_wave(sid: str) -> list[dict[str, Any]]:
        return [
            _make_beneficiary_add(sid, 2, "2026-12-10T22:01:00+06:00", cp_account_id="X-1"),
            _make_login(sid, 3, "2026-12-10T22:02:00+06:00", success=False),
            make_transfer(sid, 4, "2026-12-10T22:03:00+06:00", amount=15000, rail="INTERNAL", cp_account_id="A-2"),
            _make_mfs_cashout(sid, 5, "2026-12-10T22:04:00+06:00", amount=4000, agent_id="AG-7"),
            _make_salary_credit(sid, 6, "2026-12-10T22:05:00+06:00", amount=30000),
            make_transfer(sid, 7, "2026-12-10T22:06:00+06:00", amount=20000, rail="NPSB", cp_account_id="X-1"),
            _make_verdict(sid, 8, "2026-12-10T22:07:00+06:00", ref_seq=7, verdict="FRAUD"),
            make_transfer(sid, 9, "2026-12-10T22:08:00+06:00", amount=5000, rail="NPSB", cp_account_id="X-1"),
            _make_card_txn(sid, 10, "2026-12-10T22:09:00+06:00", amount=2500),
            _make_bill_pay(sid, 11, "2026-12-10T22:10:00+06:00", amount=1200),
            _make_remittance_in(sid, 12, "2026-12-10T22:11:00+06:00", account_id="A-2", customer=make_customer("C-2"), amount=10000),
            make_transfer(sid, 13, "2026-12-10T22:12:00+06:00", account_id="A-2", customer=make_customer("C-2"), amount=8000, rail="INTERNAL", cp_account_id="A-1"),
        ]

    ruleset = CompiledRuleset(
        version="R-SHUF",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=(
            CompiledRule(
                id="R-HOLD-20K",
                priority=10,
                enabled=True,
                when={"fact": "event.amount", "op": "eq", "value": 20000},
                then=RuleOutcome("HOLD", "MULE_ACTIVITY"),
                stop=True,
            ),
            CompiledRule(
                id="R-CONFIRMED-FRAUD",
                priority=5,
                enabled=True,
                when={"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True},
                then=RuleOutcome("DECLINE", "MULE_ACTIVITY"),
                stop=True,
            ),
        ),
    )

    async def _run() -> None:
        app_gold = create_app(compiler=StaticTestCompiler(initial=ruleset))
        app_shuf = create_app(compiler=StaticTestCompiler(initial=ruleset))
        try:
            async with _client(app_gold) as cg, _client(app_shuf) as cs:
                await cg.post("/decide", json=make_session_start("S-GOLD", gap_timeout_ms=600))
                await cs.post("/decide", json=make_session_start("S-SHUF", gap_timeout_ms=600))

                gold_events = _build_wave("S-GOLD")
                gold_by_seq: dict[int, dict[str, Any]] = {}
                for ev in gold_events:
                    r = await cg.post("/decide", json=ev)
                    assert r.status_code == 200
                    gold_by_seq[ev["seq"]] = r.json()

                shuf_events = _build_wave("S-SHUF")
                rng = random.Random(seed)
                rng.shuffle(shuf_events)

                # Hold seq=2 until last so all other shuffled events genuinely buffer out-of-order.
                non_two = [e for e in shuf_events if e["seq"] != 2]
                seq_two = next(e for e in shuf_events if e["seq"] == 2)

                async def _post_delayed(delay: float, ev: dict[str, Any]) -> tuple[int, httpx.Response]:
                    if delay:
                        await asyncio.sleep(delay)
                    return ev["seq"], await cs.post("/decide", json=ev)

                tasks = [_post_delayed(i * 0.002, ev) for i, ev in enumerate(non_two)]
                tasks.append(_post_delayed(0.05, seq_two))
                results = await asyncio.gather(*tasks)

                shuf_by_seq = {seq: resp.json() for seq, resp in results}
                assert all(resp.status_code == 200 for _, resp in results)
                assert shuf_by_seq == gold_by_seq
        finally:
            app_gold.state.engine.close()
            app_shuf.state.engine.close()

    asyncio.run(_run())


def test_ooo_wave_spanning_rules_update_success() -> None:
    """OOO wave [6, 5, 4(RULES_UPDATE), 3, 2] applies old ruleset to seq 2..3 and new ruleset to seq 5..6."""
    old_rules = CompiledRuleset(
        version="R-1",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=(
            CompiledRule(
                id="R-OLD-50K",
                priority=10,
                enabled=True,
                when={"fact": "event.amount", "op": "gte", "value": 50000},
                then=RuleOutcome("HOLD", "ACCOUNT_TAKEOVER"),
                stop=True,
            ),
        ),
    )
    new_rules = CompiledRuleset(
        version="R-2",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=(
            CompiledRule(
                id="R-NEW-5K",
                priority=10,
                enabled=True,
                when={"fact": "event.amount", "op": "gte", "value": 5000},
                then=RuleOutcome("DECLINE", "MULE_ACTIVITY", freeze=True),
                stop=True,
            ),
        ),
    )

    async def _run() -> None:
        app = create_app(compiler=StaticTestCompiler(initial=old_rules, updates=[new_rules]))
        try:
            async with _client(app) as client:
                sid = "S-OOO-RU"
                await client.post("/decide", json=make_session_start(sid, gap_timeout_ms=600))

                ev2 = make_transfer(sid, 2, "2026-12-10T22:01:00+06:00", amount=6000)
                ev3 = make_transfer(sid, 3, "2026-12-10T22:02:00+06:00", amount=8000)
                ev4 = _make_rules_update(sid, 4, "2026-12-10T22:03:00+06:00", version="R-2")
                ev5 = make_transfer(sid, 5, "2026-12-10T22:04:00+06:00", amount=6000)
                ev6 = make_transfer(sid, 6, "2026-12-10T22:05:00+06:00", amount=1000)

                async def _send(delay: float, ev: dict[str, Any]) -> httpx.Response:
                    if delay:
                        await asyncio.sleep(delay)
                    return await client.post("/decide", json=ev)

                r6, r5, r4, r3, r2 = await asyncio.gather(
                    _send(0.0, ev6),
                    _send(0.005, ev5),
                    _send(0.010, ev4),
                    _send(0.015, ev3),
                    _send(0.030, ev2),
                )
                assert all(r.status_code == 200 for r in (r2, r3, r4, r5, r6))
                assert r2.json()["decision"] == "APPROVE"
                assert r2.json()["balance_after"] == 94000
                assert r3.json()["decision"] == "APPROVE"
                assert r3.json()["balance_after"] == 86000
                assert r4.json()["decision"] == "ACK"
                assert r5.json()["decision"] == "DECLINE"
                assert r5.json()["matched_rules"] == ["R-NEW-5K"]
                assert r5.json()["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]
                assert r5.json()["balance_after"] == 86000
                assert r6.json()["decision"] == "DECLINE"
                assert r6.json()["reason_codes"] == ["ACCOUNT_FROZEN"]
        finally:
            app.state.engine.close()

    asyncio.run(_run())


def test_ooo_wave_spanning_failed_rules_update_422() -> None:
    """OOO wave spanning a failing RULES_UPDATE (422) consumes seq and keeps previous ruleset active for later seqs."""
    old_rules = CompiledRuleset(
        version="R-1",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=(
            CompiledRule(
                id="R-HOLD-10K",
                priority=10,
                enabled=True,
                when={"fact": "event.amount", "op": "gte", "value": 10000},
                then=RuleOutcome("HOLD", "CARD_TESTING"),
                stop=True,
            ),
        ),
    )

    async def _run() -> None:
        app = create_app(
            compiler=StaticTestCompiler(
                initial=old_rules,
                updates=[CompilationError("bad rule syntax")],
            )
        )
        try:
            async with _client(app) as client:
                sid = "S-OOO-RU-422"
                await client.post("/decide", json=make_session_start(sid, gap_timeout_ms=600))

                ev2 = make_transfer(sid, 2, "2026-12-10T22:01:00+06:00", amount=10000)
                ev3 = _make_rules_update(sid, 3, "2026-12-10T22:02:00+06:00", version="R-BROKEN")
                ev4 = make_transfer(sid, 4, "2026-12-10T22:03:00+06:00", amount=10000)

                async def _send(delay: float, ev: dict[str, Any]) -> httpx.Response:
                    if delay:
                        await asyncio.sleep(delay)
                    return await client.post("/decide", json=ev)

                r4, r3, r2 = await asyncio.gather(
                    _send(0.0, ev4),
                    _send(0.01, ev3),
                    _send(0.025, ev2),
                )
                assert r2.status_code == 200
                assert r2.json()["decision"] == "HOLD"
                assert r3.status_code == 422
                assert r3.json() == {"error": "COMPILATION_FAILED"}
                assert r4.status_code == 200
                assert r4.json()["decision"] == "HOLD"
                assert r4.json()["matched_rules"] == ["R-HOLD-10K"]
                assert r4.json()["balance_after"] == 80000
        finally:
            app.state.engine.close()

    asyncio.run(_run())


def test_ooo_wave_spanning_analyst_verdict_and_transfers() -> None:
    """OOO wave [5, 4(VERDICT FRAUD on 2), 3, 2(HOLD)] releases hold and flags confirmed_fraud_payees before seq=5."""
    ruleset = CompiledRuleset(
        version="R-AV-OOO",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=(
            CompiledRule(
                id="R-CONFIRMED",
                priority=5,
                enabled=True,
                when={"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True},
                then=RuleOutcome("DECLINE", "MULE_ACTIVITY", freeze=False),
                stop=True,
            ),
            CompiledRule(
                id="R-HOLD-80K",
                priority=10,
                enabled=True,
                when={"fact": "event.amount", "op": "gte", "value": 80000},
                then=RuleOutcome("HOLD", "MULE_ACTIVITY"),
                stop=True,
            ),
        ),
    )

    async def _run() -> None:
        app = create_app(compiler=StaticTestCompiler(initial=ruleset))
        try:
            async with _client(app) as client:
                sid = "S-OOO-AV"
                await client.post("/decide", json=make_session_start(sid, gap_timeout_ms=600))

                # seq=2: HOLD 80k -> bal=20k. seq=3: 30k would fail INSUFFICIENT_FUNDS (bal=20k) BEFORE verdict!
                # seq=4: VERDICT FRAUD on seq=2 -> releases 80k (bal=100k) and marks X-BAD confirmed_fraud!
                # seq=5: 30k to X-BAD -> passes funds check (bal=100k!) and hits R-CONFIRMED -> DECLINE MULE_ACTIVITY!
                ev2 = make_transfer(sid, 2, "2026-12-10T22:01:00+06:00", amount=80000, cp_account_id="X-BAD")
                ev3 = make_transfer(sid, 3, "2026-12-10T22:02:00+06:00", amount=30000, cp_account_id="X-GOOD")
                ev4 = _make_verdict(sid, 4, "2026-12-10T22:03:00+06:00", ref_seq=2, verdict="FRAUD")
                ev5 = make_transfer(sid, 5, "2026-12-10T22:04:00+06:00", amount=30000, cp_account_id="X-BAD")

                async def _send(delay: float, ev: dict[str, Any]) -> httpx.Response:
                    if delay:
                        await asyncio.sleep(delay)
                    return await client.post("/decide", json=ev)

                r5, r4, r3, r2 = await asyncio.gather(
                    _send(0.0, ev5),
                    _send(0.005, ev4),
                    _send(0.010, ev3),
                    _send(0.025, ev2),
                )
                assert r2.json()["decision"] == "HOLD"
                assert r2.json()["balance_after"] == 20000
                assert r3.json()["decision"] == "DECLINE"
                assert r3.json()["reason_codes"] == ["INSUFFICIENT_FUNDS"]
                assert r4.json()["decision"] == "ACK"
                assert r5.json()["decision"] == "DECLINE"
                assert r5.json()["reason_codes"] == ["MULE_ACTIVITY"]
                assert r5.json()["matched_rules"] == ["R-CONFIRMED"]
                assert r5.json()["balance_after"] == 100000
        finally:
            app.state.engine.close()

    asyncio.run(_run())


def test_ooo_before_session_start_returns_400_without_poisoning_seq() -> None:
    """Events arriving before SESSION_START get 400 UNKNOWN_SESSION and do not block seq=2 once started."""

    async def _run() -> None:
        app = create_app()
        try:
            async with _client(app) as client:
                sid = "S-EARLY-OOO"
                ev2 = make_transfer(sid, 2, "2026-12-10T22:01:00+06:00", amount=5000)
                early = await client.post("/decide", json=ev2)
                assert early.status_code == 400
                assert early.json() == {"error": "UNKNOWN_SESSION"}

                r1 = await client.post("/decide", json=make_session_start(sid, gap_timeout_ms=300))
                assert r1.status_code == 200

                ev3 = make_transfer(sid, 3, "2026-12-10T22:02:00+06:00", amount=7000)
                t3 = asyncio.create_task(client.post("/decide", json=ev3))
                await asyncio.sleep(0.02)
                r2 = await client.post("/decide", json=ev2)
                r3 = await t3

                assert r2.status_code == 200
                assert r2.json()["balance_after"] == 95000
                assert r3.status_code == 200
                assert r3.json()["balance_after"] == 88000
        finally:
            app.state.engine.close()

    asyncio.run(_run())


# ===========================================================================
# 2. Gap Timeouts & STALE_SEQ
# ===========================================================================


def test_gap_timeout_single_drop_and_stale_seq() -> None:
    """Single dropped seq=2 times out after ~70ms, runs seq=3, and late seq=2 gets 409 STALE_SEQ."""

    async def _run() -> None:
        app = create_app()
        try:
            async with _client(app) as client:
                sid = "S-GAP-SINGLE"
                await client.post("/decide", json=make_session_start(sid, gap_timeout_ms=70))

                ev3 = make_transfer(sid, 3, "2026-12-10T22:02:00+06:00", amount=12000)
                r3 = await client.post("/decide", json=ev3)
                assert r3.status_code == 200
                assert r3.json()["balance_after"] == 88000

                ev2 = make_transfer(sid, 2, "2026-12-10T22:01:00+06:00", amount=5000)
                r2 = await client.post("/decide", json=ev2)
                assert r2.status_code == 409
                assert r2.json() == {"error": "STALE_SEQ"}

                ev4 = make_transfer(sid, 4, "2026-12-10T22:03:00+06:00", amount=8000)
                r4 = await client.post("/decide", json=ev4)
                assert r4.status_code == 200
                assert r4.json()["balance_after"] == 80000
        finally:
            app.state.engine.close()

    asyncio.run(_run())


def test_gap_timeout_consecutive_multi_drop() -> None:
    """Dropping seq=2,3,4 while seq=6,5 arrive skips straight to seq=5..6 on timeout and rejects 2,3,4 as STALE_SEQ."""

    async def _run() -> None:
        app = create_app()
        try:
            async with _client(app) as client:
                sid = "S-GAP-MULTI"
                await client.post("/decide", json=make_session_start(sid, gap_timeout_ms=70))

                ev6 = make_transfer(sid, 6, "2026-12-10T22:06:00+06:00", amount=4000)
                ev5 = make_transfer(sid, 5, "2026-12-10T22:05:00+06:00", amount=6000)

                t6 = asyncio.create_task(client.post("/decide", json=ev6))
                await asyncio.sleep(0.015)
                t5 = asyncio.create_task(client.post("/decide", json=ev5))

                r5, r6 = await asyncio.gather(t5, t6)
                assert r5.status_code == 200
                assert r5.json()["balance_after"] == 94000
                assert r6.status_code == 200
                assert r6.json()["balance_after"] == 90000

                for dropped_seq in (2, 3, 4):
                    r = await client.post(
                        "/decide",
                        json=make_transfer(sid, dropped_seq, f"2026-12-10T22:0{dropped_seq}:00+06:00", amount=1000),
                    )
                    assert r.status_code == 409
                    assert r.json() == {"error": "STALE_SEQ"}
        finally:
            app.state.engine.close()

    asyncio.run(_run())


def test_gap_timeout_partial_arrival_before_timeout_rearms_for_next_gap() -> None:
    """seq=4 arrives (starts timer); seq=2 arrives before timeout (drains 2, rearms timer for missing 3); 3 times out -> 4 drains."""

    async def _run() -> None:
        app = create_app()
        try:
            async with _client(app) as client:
                sid = "S-GAP-PARTIAL"
                await client.post("/decide", json=make_session_start(sid, gap_timeout_ms=80))

                ev4 = make_transfer(sid, 4, "2026-12-10T22:04:00+06:00", amount=15000)
                ev2 = make_transfer(sid, 2, "2026-12-10T22:01:00+06:00", amount=5000)

                t4 = asyncio.create_task(client.post("/decide", json=ev4))
                await asyncio.sleep(0.03)
                assert not t4.done()

                r2 = await client.post("/decide", json=ev2)
                assert r2.status_code == 200
                assert r2.json()["balance_after"] == 95000

                # seq=4 should still wait for the second gap timeout on seq=3.
                await asyncio.sleep(0.02)
                assert not t4.done()

                r4 = await t4
                assert r4.status_code == 200
                assert r4.json()["balance_after"] == 80000

                r3 = await client.post(
                    "/decide",
                    json=make_transfer(sid, 3, "2026-12-10T22:02:00+06:00", amount=1000),
                )
                assert r3.status_code == 409
                assert r3.json() == {"error": "STALE_SEQ"}
        finally:
            app.state.engine.close()

    asyncio.run(_run())


def test_gap_timeout_dropped_rules_update_keeps_old_rules_active() -> None:
    """Dropped RULES_UPDATE never compiles; old rules remain active and late RULES_UPDATE gets STALE_SEQ."""
    old_rules = CompiledRuleset(version="R-1", default_decision="APPROVE", default_reason="NONE", rules=())
    new_rules = CompiledRuleset(
        version="R-2",
        default_decision="DECLINE",
        default_reason="MULE_ACTIVITY",
        rules=(),
    )

    async def _run() -> None:
        compiler = DelayedSpyCompiler(initial=old_rules, updates=[new_rules])
        app = create_app(compiler=compiler)
        try:
            async with _client(app) as client:
                sid = "S-DROP-RU"
                await client.post("/decide", json=make_session_start(sid, gap_timeout_ms=70))

                # Drop seq=2 (RULES_UPDATE). Send seq=3 (TRANSFER).
                r3 = await client.post(
                    "/decide",
                    json=make_transfer(sid, 3, "2026-12-10T22:02:00+06:00", amount=10000),
                )
                assert r3.status_code == 200
                assert r3.json()["decision"] == "APPROVE"
                assert compiler.update_calls == 0

                # Late RULES_UPDATE at seq=2 -> STALE_SEQ, still must NOT compile or update!
                r2 = await client.post(
                    "/decide",
                    json=_make_rules_update(sid, 2, "2026-12-10T22:01:00+06:00", version="R-2"),
                )
                assert r2.status_code == 409
                assert r2.json() == {"error": "STALE_SEQ"}
                assert compiler.update_calls == 0

                r4 = await client.post(
                    "/decide",
                    json=make_transfer(sid, 4, "2026-12-10T22:03:00+06:00", amount=10000),
                )
                assert r4.status_code == 200
                assert r4.json()["decision"] == "APPROVE"
        finally:
            app.state.engine.close()

    asyncio.run(_run())


def test_gap_timeout_dropped_login_not_counted_in_failed_logins() -> None:
    """Dropped failed LOGIN at seq=4 is excluded from f.failed_logins_30m and rejected late with STALE_SEQ."""
    ruleset = CompiledRuleset(
        version="R-FAIL-CNT",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=(
            CompiledRule(
                id="R-3-FAILS",
                priority=10,
                enabled=True,
                when={"fact": "f.failed_logins_30m", "op": "gte", "value": 3},
                then=RuleOutcome("HOLD", "ACCOUNT_TAKEOVER"),
                stop=True,
            ),
        ),
    )

    async def _run() -> None:
        app = create_app(compiler=StaticTestCompiler(initial=ruleset))
        try:
            async with _client(app) as client:
                sid = "S-DROP-LOGIN"
                await client.post("/decide", json=make_session_start(sid, gap_timeout_ms=70))

                await client.post("/decide", json=_make_login(sid, 2, "2026-12-10T22:01:00+06:00", success=False))
                await client.post("/decide", json=_make_login(sid, 3, "2026-12-10T22:02:00+06:00", success=False))

                # Drop seq=4 (3rd failed login); send seq=5 TRANSFER.
                r5 = await client.post(
                    "/decide",
                    json=make_transfer(sid, 5, "2026-12-10T22:04:00+06:00", amount=5000),
                )
                assert r5.status_code == 200
                assert r5.json()["decision"] == "APPROVE"
                assert r5.json()["facts"]["f.failed_logins_30m"] == 2

                r4 = await client.post(
                    "/decide",
                    json=_make_login(sid, 4, "2026-12-10T22:03:00+06:00", success=False),
                )
                assert r4.status_code == 409
                assert r4.json() == {"error": "STALE_SEQ"}
        finally:
            app.state.engine.close()

    asyncio.run(_run())


def test_gap_timeout_dropped_sim_swap_not_counted_in_mins_since_sim_swap() -> None:
    """Dropped SIM_SWAP at seq=2 leaves f.mins_since_sim_swap missing so R-ATO-02 does not fire."""

    async def _run() -> None:
        app = create_app(compiler=StaticTestCompiler(initial=build_night_0_initial_ruleset()))
        try:
            async with _client(app) as client:
                sid = "S-DROP-SIM"
                await client.post("/decide", json=make_session_start(sid, gap_timeout_ms=70))

                # Drop seq=2 SIM_SWAP; send seq=3 big transfer to new payee.
                r3 = await client.post(
                    "/decide",
                    json=make_transfer(
                        sid, 3, "2026-12-10T22:05:00+06:00", amount=60000, cp_account_id="X-NEW", first_seen=None
                    ),
                )
                assert r3.status_code == 200
                assert r3.json()["decision"] == "APPROVE"
                assert r3.json()["facts"]["f.mins_since_sim_swap"] is None
                assert r3.json()["balance_after"] == 40000

                r2 = await client.post("/decide", json=_make_sim_swap(sid, 2, "2026-12-10T22:01:00+06:00"))
                assert r2.status_code == 409
                assert r2.json() == {"error": "STALE_SEQ"}
        finally:
            app.state.engine.close()

    asyncio.run(_run())


def test_gap_timeout_verdict_referencing_dropped_transfer() -> None:
    """ANALYST_VERDICT(FRAUD) referencing a dropped TRANSFER is a safe ACK with no balance or fraud-payee effect."""
    ruleset = CompiledRuleset(
        version="R-AV-DROP",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=(
            CompiledRule(
                id="R-CONFIRMED",
                priority=5,
                enabled=True,
                when={"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True},
                then=RuleOutcome("DECLINE", "MULE_ACTIVITY"),
                stop=True,
            ),
        ),
    )

    async def _run() -> None:
        app = create_app(compiler=StaticTestCompiler(initial=ruleset))
        try:
            async with _client(app) as client:
                sid = "S-DROP-TXN-AV"
                await client.post("/decide", json=make_session_start(sid, gap_timeout_ms=70))

                # Drop seq=2 TRANSFER to X-MULE; send seq=3 VERDICT FRAUD ref_seq=2.
                r3 = await client.post(
                    "/decide",
                    json=_make_verdict(sid, 3, "2026-12-10T22:02:00+06:00", ref_seq=2, verdict="FRAUD"),
                )
                assert r3.status_code == 200
                assert r3.json()["decision"] == "ACK"

                # seq=4 TRANSFER to X-MULE must NOT see confirmed_fraud=True.
                r4 = await client.post(
                    "/decide",
                    json=make_transfer(sid, 4, "2026-12-10T22:03:00+06:00", amount=5000, cp_account_id="X-MULE"),
                )
                assert r4.status_code == 200
                assert r4.json()["decision"] == "APPROVE"
                assert r4.json()["facts"]["counterparty.confirmed_fraud"] is False
                assert r4.json()["balance_after"] == 95000

                r2 = await client.post(
                    "/decide",
                    json=make_transfer(sid, 2, "2026-12-10T22:01:00+06:00", amount=5000, cp_account_id="X-MULE"),
                )
                assert r2.status_code == 409
                assert r2.json() == {"error": "STALE_SEQ"}
        finally:
            app.state.engine.close()

    asyncio.run(_run())


def test_gap_timeout_stale_seq_vs_400_validation_precedence() -> None:
    """Validation runs before sequencing: invalid stale seq returns 400 while valid stale seq returns 409 STALE_SEQ."""

    async def _run() -> None:
        app = create_app()
        try:
            async with _client(app) as client:
                sid = "S-STALE-VAL"
                await client.post("/decide", json=make_session_start(sid, gap_timeout_ms=65))

                r3 = await client.post(
                    "/decide",
                    json=make_transfer(sid, 3, "2026-12-10T22:02:00+06:00", amount=5000),
                )
                assert r3.status_code == 200

                # Valid stale seq=2 -> 409 STALE_SEQ.
                r2_valid = await client.post(
                    "/decide",
                    json=make_transfer(sid, 2, "2026-12-10T22:01:00+06:00", amount=5000),
                )
                assert r2_valid.status_code == 409
                assert r2_valid.json() == {"error": "STALE_SEQ"}

                # Stale seq=2 with UNKNOWN_ACCOUNT -> 400 UNKNOWN_ACCOUNT.
                r2_bad_acc = await client.post(
                    "/decide",
                    json=make_transfer(sid, 2, "2026-12-10T22:01:00+06:00", account_id="A-NOPE", amount=5000),
                )
                assert r2_bad_acc.status_code == 400
                assert r2_bad_acc.json() == {"error": "UNKNOWN_ACCOUNT"}
        finally:
            app.state.engine.close()

    asyncio.run(_run())


def test_gap_timeout_non_contiguous_multi_gap_chain() -> None:
    """Multiple sequential gap-timeout waves advance next_seq cleanly and reject all skipped seqs as STALE_SEQ."""

    async def _run() -> None:
        app = create_app()
        try:
            async with _client(app) as client:
                sid = "S-GAP-CHAIN"
                await client.post("/decide", json=make_session_start(sid, gap_timeout_ms=65))

                # Wave 1: skip 2, execute 3.
                r3 = await client.post("/decide", json=make_transfer(sid, 3, "2026-12-10T22:01:00+06:00", amount=10000))
                assert r3.status_code == 200
                assert r3.json()["balance_after"] == 90000

                # Wave 2: skip 4, 5; send 7 then 6 -> drains 6 then 7.
                t7 = asyncio.create_task(
                    client.post("/decide", json=make_transfer(sid, 7, "2026-12-10T22:05:00+06:00", amount=20000))
                )
                await asyncio.sleep(0.015)
                t6 = asyncio.create_task(
                    client.post("/decide", json=make_transfer(sid, 6, "2026-12-10T22:04:00+06:00", amount=15000))
                )
                r6, r7 = await asyncio.gather(t6, t7)
                assert r6.json()["balance_after"] == 75000
                assert r7.json()["balance_after"] == 55000

                for skipped in (2, 4, 5):
                    r = await client.post(
                        "/decide",
                        json=make_transfer(sid, skipped, f"2026-12-10T22:0{skipped}:00+06:00", amount=1000),
                    )
                    assert r.status_code == 409
                    assert r.json() == {"error": "STALE_SEQ"}
        finally:
            app.state.engine.close()

    asyncio.run(_run())


# ===========================================================================
# 3. Idempotency & PAYLOAD_MISMATCH
# ===========================================================================


def test_idempotency_duplicate_after_rules_update_preserves_pre_update_response() -> None:
    """Replaying seq=2 after RULES_UPDATE returns original decision, facts, matched_rules, and balance_after."""
    r1 = CompiledRuleset(
        version="R-1",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=(
            CompiledRule(
                id="R-CHECK-AVG",
                priority=10,
                enabled=True,
                when={"fact": "txn.amount_pct_of_monthly_avg", "op": "gte", "value": 500},
                then=RuleOutcome("HOLD", "SOCIAL_ENGINEERING_SCAM"),
                stop=True,
            ),
        ),
    )
    r2 = CompiledRuleset(
        version="R-2",
        default_decision="DECLINE",
        default_reason="MULE_ACTIVITY",
        rules=(
            CompiledRule(
                id="R-NEW-DECLINE",
                priority=1,
                enabled=True,
                when={"fact": "account.balance", "op": "gte", "value": 0},
                then=RuleOutcome("DECLINE", "ACCOUNT_TAKEOVER", freeze=True),
                stop=True,
            ),
        ),
    )

    async def _run() -> None:
        app = create_app(compiler=StaticTestCompiler(initial=r1, updates=[r2]))
        try:
            async with _client(app) as client:
                sid = "S-IDEM-RU"
                await client.post("/decide", json=make_session_start(sid))

                ev2 = make_transfer(sid, 2, "2026-12-10T22:01:00+06:00", amount=10000)
                orig = await client.post("/decide", json=ev2)
                assert orig.status_code == 200
                assert orig.json()["decision"] == "APPROVE"
                assert orig.json()["balance_after"] == 90000
                assert "txn.amount_pct_of_monthly_avg" in orig.json()["facts"]

                ru = await client.post("/decide", json=_make_rules_update(sid, 3, "2026-12-10T22:02:00+06:00"))
                assert ru.status_code == 200

                # New event seq=4 is DECLINE + FREEZE under R-2.
                ev4 = make_transfer(sid, 4, "2026-12-10T22:03:00+06:00", amount=1000)
                r4 = await client.post("/decide", json=ev4)
                assert r4.json()["decision"] == "DECLINE"

                # Replay seq=2 -> must match orig bit-for-bit!
                replay = await client.post("/decide", json=ev2)
                assert replay.status_code == 200
                assert replay.json() == orig.json()
        finally:
            app.state.engine.close()

    asyncio.run(_run())


def test_idempotency_duplicate_after_freeze_verdict_and_session_end() -> None:
    """Replaying events after FREEZE, ANALYST_VERDICT, and SESSION_END returns exact original cached responses."""
    ruleset = CompiledRuleset(
        version="R-IDEM-STATE",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=(
            CompiledRule(
                id="R-HOLD-20K",
                priority=10,
                enabled=True,
                when={"fact": "event.amount", "op": "eq", "value": 20000},
                then=RuleOutcome("HOLD", "MULE_ACTIVITY"),
                stop=True,
            ),
            CompiledRule(
                id="R-FREEZE-30K",
                priority=20,
                enabled=True,
                when={"fact": "event.amount", "op": "eq", "value": 30000},
                then=RuleOutcome("DECLINE", "ACCOUNT_TAKEOVER", freeze=True),
                stop=True,
            ),
        ),
    )

    async def _run() -> None:
        app = create_app(compiler=StaticTestCompiler(initial=ruleset))
        try:
            async with _client(app) as client:
                sid = "S-IDEM-END"
                ev1 = make_session_start(sid)
                ev2 = make_transfer(sid, 2, "2026-12-10T22:01:00+06:00", amount=10000)
                ev3 = make_transfer(sid, 3, "2026-12-10T22:02:00+06:00", amount=20000)
                ev4 = make_transfer(sid, 4, "2026-12-10T22:03:00+06:00", amount=30000)
                ev5 = _make_verdict(sid, 5, "2026-12-10T22:04:00+06:00", ref_seq=3, verdict="FRAUD")
                ev6 = _make_session_end(sid, 6, "2026-12-10T22:05:00+06:00")

                originals = []
                for ev in (ev1, ev2, ev3, ev4, ev5, ev6):
                    r = await client.post("/decide", json=ev)
                    assert r.status_code == 200
                    originals.append(r.json())

                assert originals[1]["balance_after"] == 90000
                assert originals[2]["decision"] == "HOLD"
                assert originals[2]["balance_after"] == 70000
                assert originals[3]["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]

                for ev, orig_body in zip((ev1, ev2, ev3, ev4, ev5, ev6), originals):
                    rep = await client.post("/decide", json=ev)
                    assert rep.status_code == 200
                    assert rep.json() == orig_body
        finally:
            app.state.engine.close()

    asyncio.run(_run())


def test_idempotency_duplicate_and_mismatch_of_422_session_start() -> None:
    """Failed SESSION_START (422) caches 422 without re-compiling, returns PAYLOAD_MISMATCH on edits, and fallback rules work."""

    async def _run() -> None:
        compiler = DelayedSpyCompiler(initial=CompilationError("invalid initial rules"))
        app = create_app(compiler=compiler)
        try:
            async with _client(app) as client:
                sid = "S-422-START"
                ev1 = make_session_start(sid, default_decision="HOLD", default_reason="MULE_ACTIVITY")

                r1 = await client.post("/decide", json=ev1)
                assert r1.status_code == 422
                assert r1.json() == {"error": "COMPILATION_FAILED"}
                assert compiler.start_calls == 1

                # Duplicate -> cached 422, compiler NOT called again.
                r1_dup = await client.post("/decide", json=ev1)
                assert r1_dup.status_code == 422
                assert r1_dup.json() == {"error": "COMPILATION_FAILED"}
                assert compiler.start_calls == 1

                # Mismatch -> 409 PAYLOAD_MISMATCH.
                ev1_bad = make_session_start(sid, gap_timeout_ms=999, default_decision="HOLD", default_reason="MULE_ACTIVITY")
                r1_mis = await client.post("/decide", json=ev1_bad)
                assert r1_mis.status_code == 409
                assert r1_mis.json() == {"error": "PAYLOAD_MISMATCH"}

                # Night exists with config default rules (HOLD / MULE_ACTIVITY).
                r2 = await client.post("/decide", json=make_transfer(sid, 2, "2026-12-10T22:01:00+06:00", amount=5000))
                assert r2.status_code == 200
                assert r2.json()["decision"] == "HOLD"
                assert r2.json()["reason_codes"] == ["MULE_ACTIVITY"]
        finally:
            app.state.engine.close()

    asyncio.run(_run())


def test_idempotency_duplicate_and_mismatch_of_422_rules_update() -> None:
    """Failed RULES_UPDATE (422) caches 422, rejects mismatches with 409, and preserves previous ruleset."""

    async def _run() -> None:
        compiler = DelayedSpyCompiler(
            initial=build_night_0_initial_ruleset(),
            updates=[CompilationError("broken update")],
        )
        app = create_app(compiler=compiler)
        try:
            async with _client(app) as client:
                sid = "S-422-RU"
                await client.post("/decide", json=make_session_start(sid))

                ev2 = _make_rules_update(sid, 2, "2026-12-10T22:01:00+06:00", version="R-BAD")
                r2 = await client.post("/decide", json=ev2)
                assert r2.status_code == 422
                assert r2.json() == {"error": "COMPILATION_FAILED"}
                assert compiler.update_calls == 1

                r2_dup = await client.post("/decide", json=ev2)
                assert r2_dup.status_code == 422
                assert r2_dup.json() == {"error": "COMPILATION_FAILED"}
                assert compiler.update_calls == 1

                ev2_mis = _make_rules_update(sid, 2, "2026-12-10T22:01:00+06:00", version="R-OTHER")
                r2_mis = await client.post("/decide", json=ev2_mis)
                assert r2_mis.status_code == 409
                assert r2_mis.json() == {"error": "PAYLOAD_MISMATCH"}
        finally:
            app.state.engine.close()

    asyncio.run(_run())


def test_concurrent_inflight_duplicates_and_mismatch() -> None:
    """Duplicates arriving while RULES_UPDATE is in-flight share its result; mismatches return 409 immediately."""
    new_rules = CompiledRuleset(
        version="R-2",
        default_decision="HOLD",
        default_reason="MULE_ACTIVITY",
        rules=(),
    )

    async def _run() -> None:
        compiler = DelayedSpyCompiler(
            initial=build_night_0_initial_ruleset(),
            updates=[new_rules],
            update_delay_s=0.06,
        )
        app = create_app(compiler=compiler)
        try:
            async with _client(app) as client:
                sid = "S-INFLIGHT"
                await client.post("/decide", json=make_session_start(sid, gap_timeout_ms=500))

                ev2 = _make_rules_update(sid, 2, "2026-12-10T22:01:00+06:00", version="R-2")
                ev2_mis = _make_rules_update(sid, 2, "2026-12-10T22:01:00+06:00", version="R-DIFF")

                t_main = asyncio.create_task(client.post("/decide", json=ev2))
                await asyncio.sleep(0.015)

                t_dup1 = asyncio.create_task(client.post("/decide", json=ev2))
                t_dup2 = asyncio.create_task(client.post("/decide", json=ev2))
                r_mis1, r_mis2 = await asyncio.gather(
                    client.post("/decide", json=ev2_mis),
                    client.post("/decide", json=ev2_mis),
                )
                assert r_mis1.status_code == 409 and r_mis1.json() == {"error": "PAYLOAD_MISMATCH"}
                assert r_mis2.status_code == 409 and r_mis2.json() == {"error": "PAYLOAD_MISMATCH"}

                r_main, r_dup1, r_dup2 = await asyncio.gather(t_main, t_dup1, t_dup2)
                assert r_main.status_code == 200
                assert r_dup1.status_code == 200 and r_dup1.json() == r_main.json()
                assert r_dup2.status_code == 200 and r_dup2.json() == r_main.json()
                assert compiler.update_calls == 1
        finally:
            app.state.engine.close()

    asyncio.run(_run())


def test_concurrent_inflight_422_duplicates() -> None:
    """Concurrent duplicates of an in-flight failing RULES_UPDATE all receive 422 COMPILATION_FAILED once compiled."""

    async def _run() -> None:
        compiler = DelayedSpyCompiler(
            initial=build_night_0_initial_ruleset(),
            updates=[CompilationError("slow failure")],
            update_delay_s=0.06,
        )
        app = create_app(compiler=compiler)
        try:
            async with _client(app) as client:
                sid = "S-INFLIGHT-422"
                await client.post("/decide", json=make_session_start(sid, gap_timeout_ms=500))

                ev2 = _make_rules_update(sid, 2, "2026-12-10T22:01:00+06:00", version="R-FAIL")
                t_main = asyncio.create_task(client.post("/decide", json=ev2))
                await asyncio.sleep(0.015)
                resps = await asyncio.gather(
                    t_main,
                    client.post("/decide", json=ev2),
                    client.post("/decide", json=ev2),
                )
                assert all(r.status_code == 422 for r in resps)
                assert all(r.json() == {"error": "COMPILATION_FAILED"} for r in resps)
                assert compiler.update_calls == 1
        finally:
            app.state.engine.close()

    asyncio.run(_run())


def test_buffered_duplicates_and_mismatch_before_gap_fill() -> None:
    """While seq=3 sits in reorder buffer, mismatch returns 409 immediately and duplicates resolve once seq=2 arrives."""

    async def _run() -> None:
        app = create_app()
        try:
            async with _client(app) as client:
                sid = "S-BUF-DUP"
                await client.post("/decide", json=make_session_start(sid, gap_timeout_ms=400))

                ev2 = make_transfer(sid, 2, "2026-12-10T22:01:00+06:00", amount=10000)
                ev3 = make_transfer(sid, 3, "2026-12-10T22:02:00+06:00", amount=25000)
                ev3_mis = make_transfer(sid, 3, "2026-12-10T22:02:00+06:00", amount=25001)

                t3_a = asyncio.create_task(client.post("/decide", json=ev3))
                await asyncio.sleep(0.015)
                t3_b = asyncio.create_task(client.post("/decide", json=ev3))
                t3_c = asyncio.create_task(client.post("/decide", json=ev3))
                await asyncio.sleep(0.01)

                # Mismatch against buffered seq=3 resolves immediately while seq=3 is still waiting.
                r_mis = await client.post("/decide", json=ev3_mis)
                assert r_mis.status_code == 409
                assert r_mis.json() == {"error": "PAYLOAD_MISMATCH"}
                assert not t3_a.done()

                r2 = await client.post("/decide", json=ev2)
                assert r2.status_code == 200
                assert r2.json()["balance_after"] == 90000

                r3_a, r3_b, r3_c = await asyncio.gather(t3_a, t3_b, t3_c)
                assert r3_a.status_code == 200
                assert r3_a.json()["balance_after"] == 65000
                assert r3_b.json() == r3_a.json()
                assert r3_c.json() == r3_a.json()
        finally:
            app.state.engine.close()

    asyncio.run(_run())


def test_key_reordering_equivalence_raw_json_bytes() -> None:
    """Deeply reordered JSON object keys in raw HTTP bodies are treated as exact idempotent duplicates."""

    async def _run() -> None:
        app = create_app()
        try:
            async with _client(app) as client:
                sid = "S-KEY-ORDER"
                ev1 = make_session_start(sid)
                ev2 = make_transfer(sid, 2, "2026-12-10T22:01:00+06:00", amount=12000)

                r1 = await client.post(
                    "/decide",
                    content=json.dumps(ev1).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                assert r1.status_code == 200

                r1_rev = await client.post(
                    "/decide",
                    content=json.dumps(_reverse_keys_deep(ev1)).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                assert r1_rev.status_code == 200
                assert r1_rev.json() == r1.json()

                r2 = await client.post(
                    "/decide",
                    content=json.dumps(ev2).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                assert r2.status_code == 200

                r2_rev = await client.post(
                    "/decide",
                    content=json.dumps(_reverse_keys_deep(ev2)).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                assert r2_rev.status_code == 200
                assert r2_rev.json() == r2.json()
        finally:
            app.state.engine.close()

    asyncio.run(_run())


@pytest.mark.parametrize(
    ("case_name", "patch_a", "patch_b"),
    [
        ("int_vs_bool_1_vs_true", {"meta_flag": 1}, {"meta_flag": True}),
        ("int_vs_bool_0_vs_false", {"meta_flag": 0}, {"meta_flag": False}),
        ("null_vs_absent_memo", {"memo": None}, {}),
        ("int_vs_float_1_vs_1_0", {"meta_val": 1}, {"meta_val": 1.0}),
    ],
)
def test_canonical_payload_mismatch_type_and_null_distinctions(
    case_name: str, patch_a: dict[str, Any], patch_b: dict[str, Any]
) -> None:
    """Canonical payload equality distinguishes 1 vs true, 0 vs false, null vs absent, and 1 vs 1.0."""

    async def _run() -> None:
        app = create_app()
        try:
            async with _client(app) as client:
                sid = f"S-CANON-{case_name}"
                await client.post("/decide", json=make_session_start(sid))

                base = make_transfer(sid, 2, "2026-12-10T22:01:00+06:00", amount=2000, memo=None)
                ev_a = {**base, **patch_a}
                ev_b = {**base, **patch_b}

                ra = await client.post("/decide", json=ev_a)
                assert ra.status_code == 200

                rb = await client.post("/decide", json=ev_b)
                assert rb.status_code == 409
                assert rb.json() == {"error": "PAYLOAD_MISMATCH"}
        finally:
            app.state.engine.close()

    asyncio.run(_run())


# ===========================================================================
# 4. High-Concurrency Stress
# ===========================================================================


def test_rush_hour_30_mixed_events_same_account() -> None:
    """30 scrambled concurrent requests (TRANSFER, MFS_CASHOUT, SALARY_CREDIT, HOLD, FREEZE, VERDICT) preserve exact ledger math."""
    ruleset = CompiledRuleset(
        version="R-RUSH",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=(
            CompiledRule(
                id="R-FREEZE-9999",
                priority=5,
                enabled=True,
                when={"fact": "event.amount", "op": "eq", "value": 9999},
                then=RuleOutcome("DECLINE", "ACCOUNT_TAKEOVER", freeze=True),
                stop=True,
            ),
            CompiledRule(
                id="R-HOLD-7000",
                priority=10,
                enabled=True,
                when={"fact": "event.amount", "op": "eq", "value": 7000},
                then=RuleOutcome("HOLD", "MULE_ACTIVITY"),
                stop=True,
            ),
        ),
    )

    async def _run() -> None:
        app = create_app(compiler=StaticTestCompiler(initial=ruleset))
        try:
            async with _client(app) as client:
                sid = "S-RUSH-30"
                await client.post(
                    "/decide",
                    json=make_session_start(
                        sid,
                        accounts=[
                            {"account_id": "A-1", "customer_id": "C-1", "balance": 100000},
                            {"account_id": "A-2", "customer_id": "C-2", "balance": 0},
                        ],
                        hold_capacity_per_hour=2,
                        gap_timeout_ms=600,
                    ),
                )

                # Build 30 events seq=2..31 in the same Dhaka hour 22:
                # seq 2..6: 5 TRANSFERs of 5000 (APPROVE, bal: 95k..75k)
                # seq 7: HOLD TRANSFER INTERNAL to A-2, 7000 (cap 1/2, bal=68k)
                # seq 8: HOLD MFS_CASHOUT, 7000 (cap 2/2, bal=61k)
                # seq 9: HOLD-rule TRANSFER, 7000 -> cap exceeded -> APPROVE (HOLD_CAPACITY_EXCEEDED, bal=54k)
                # seq 10: SALARY_CREDIT +20000 (bal=74k)
                # seq 11..15: 5 MFS_CASHOUTs of 2000 (APPROVE, bal: 72k..64k)
                # seq 16: VERDICT LEGIT on seq=7 (INTERNAL capture -> A-2 += 7000, A-1 bal=64k)
                # seq 17: VERDICT FRAUD on seq=8 (release 7000 -> A-1 bal=71k)
                # seq 18..24: 7 TRANSFERs of 3000 (APPROVE, bal: 68k..50k)
                # seq 25: FREEZE TRANSFER 9999 -> DECLINE ACCOUNT_TAKEOVER + FREEZE (bal=50k)
                # seq 26..28: 3 money-out events -> DECLINE ACCOUNT_FROZEN (bal=50k)
                # seq 29: SALARY_CREDIT +15000 on frozen account -> APPROVE! (bal=65k)
                # seq 30..31: 2 TRANSFERs -> DECLINE ACCOUNT_FROZEN (bal=65k)
                events: list[dict[str, Any]] = []
                for s in range(2, 7):
                    events.append(make_transfer(sid, s, f"2026-12-10T22:00:{s:02d}+06:00", amount=5000))
                events.append(make_transfer(sid, 7, "2026-12-10T22:00:07+06:00", amount=7000, rail="INTERNAL", cp_account_id="A-2"))
                events.append(_make_mfs_cashout(sid, 8, "2026-12-10T22:00:08+06:00", amount=7000))
                events.append(make_transfer(sid, 9, "2026-12-10T22:00:09+06:00", amount=7000))
                events.append(_make_salary_credit(sid, 10, "2026-12-10T22:00:10+06:00", amount=20000))
                for s in range(11, 16):
                    events.append(_make_mfs_cashout(sid, s, f"2026-12-10T22:00:{s:02d}+06:00", amount=2000))
                events.append(_make_verdict(sid, 16, "2026-12-10T22:00:16+06:00", ref_seq=7, verdict="LEGIT"))
                events.append(_make_verdict(sid, 17, "2026-12-10T22:00:17+06:00", ref_seq=8, verdict="FRAUD"))
                for s in range(18, 25):
                    events.append(make_transfer(sid, s, f"2026-12-10T22:00:{s:02d}+06:00", amount=3000))
                events.append(make_transfer(sid, 25, "2026-12-10T22:00:25+06:00", amount=9999))
                events.append(make_transfer(sid, 26, "2026-12-10T22:00:26+06:00", amount=1000))
                events.append(_make_mfs_cashout(sid, 27, "2026-12-10T22:00:27+06:00", amount=1000))
                events.append(make_transfer(sid, 28, "2026-12-10T22:00:28+06:00", amount=1000))
                events.append(_make_salary_credit(sid, 29, "2026-12-10T22:00:29+06:00", amount=15000))
                events.append(make_transfer(sid, 30, "2026-12-10T22:00:30+06:00", amount=1000))
                events.append(_make_mfs_cashout(sid, 31, "2026-12-10T22:00:31+06:00", amount=1000))
                assert len(events) == 30

                scrambled = list(events)
                random.Random(99).shuffle(scrambled)

                resps = await asyncio.gather(*(client.post("/decide", json=ev) for ev in scrambled))
                assert all(r.status_code == 200 for r in resps)
                by_seq = {ev["seq"]: r.json() for ev, r in zip(scrambled, resps)}

                assert by_seq[6]["balance_after"] == 75000
                assert by_seq[7]["decision"] == "HOLD" and by_seq[7]["balance_after"] == 68000
                assert by_seq[8]["decision"] == "HOLD" and by_seq[8]["balance_after"] == 61000
                assert by_seq[9]["decision"] == "APPROVE"
                assert by_seq[9]["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
                assert by_seq[9]["balance_after"] == 54000
                assert by_seq[10]["balance_after"] == 74000
                assert by_seq[15]["balance_after"] == 64000
                assert by_seq[24]["balance_after"] == 50000
                assert by_seq[25]["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]
                assert by_seq[26]["reason_codes"] == ["ACCOUNT_FROZEN"]
                assert by_seq[27]["reason_codes"] == ["ACCOUNT_FROZEN"]
                assert by_seq[28]["reason_codes"] == ["ACCOUNT_FROZEN"]
                assert by_seq[29]["decision"] == "APPROVE" and by_seq[29]["balance_after"] == 65000
                assert by_seq[30]["reason_codes"] == ["ACCOUNT_FROZEN"]
                assert by_seq[31]["reason_codes"] == ["ACCOUNT_FROZEN"] and by_seq[31]["balance_after"] == 65000

                # Verify A-2 received the captured INTERNAL HOLD of 7000 from seq=7.
                r32 = await client.post(
                    "/decide",
                    json=make_transfer(
                        sid, 32, "2026-12-10T22:00:32+06:00",
                        account_id="A-2", customer=make_customer("C-2"), amount=7000,
                    ),
                )
                assert r32.status_code == 200
                assert r32.json()["decision"] == "APPROVE"
                assert r32.json()["balance_after"] == 0
        finally:
            app.state.engine.close()

    asyncio.run(_run())


def test_10_concurrent_isolated_sessions_identical_ids() -> None:
    """10 concurrent sessions sharing identical account_id, customer_id, cp_account_id, and seqs have zero cross-talk."""
    rule_hold_and_confirmed = CompiledRuleset(
        version="R-ISO-EVEN",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=(
            CompiledRule(
                id="R-CONFIRMED",
                priority=5,
                enabled=True,
                when={"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True},
                then=RuleOutcome("DECLINE", "MULE_ACTIVITY"),
                stop=True,
            ),
            CompiledRule(
                id="R-HOLD-6K",
                priority=10,
                enabled=True,
                when={"fact": "event.amount", "op": "eq", "value": 6000},
                then=RuleOutcome("HOLD", "MULE_ACTIVITY"),
                stop=True,
            ),
        ),
    )
    rule_freeze_big = CompiledRuleset(
        version="R-ISO-ODD",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=(
            CompiledRule(
                id="R-CONFIRMED",
                priority=5,
                enabled=True,
                when={"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True},
                then=RuleOutcome("DECLINE", "MULE_ACTIVITY"),
                stop=True,
            ),
            CompiledRule(
                id="R-FREEZE-6K",
                priority=10,
                enabled=True,
                when={"fact": "event.amount", "op": "eq", "value": 6000},
                then=RuleOutcome("DECLINE", "ACCOUNT_TAKEOVER", freeze=True),
                stop=True,
            ),
        ),
    )

    class PerSessionCompiler(RuleCompiler):
        async def compile_initial_ruleset(self, raw_ruleset: dict[str, Any]) -> CompiledRuleset:
            await asyncio.sleep(0.005)
            return rule_hold_and_confirmed if raw_ruleset["version"] == "EVEN" else rule_freeze_big

        async def compile_ruleset_update(
            self, raw_ruleset: dict[str, Any], current_ruleset: CompiledRuleset
        ) -> CompiledRuleset:
            return current_ruleset

    async def _run() -> None:
        app = create_app(compiler=PerSessionCompiler())
        try:
            async with _client(app) as client:

                async def _run_session(idx: int) -> None:
                    sid = f"S-ISO-10-{idx}"
                    is_even = idx % 2 == 0
                    opening = (idx + 1) * 10000
                    hold_cap = 0 if idx in (0, 4) else 2
                    start = make_session_start(
                        sid,
                        accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": opening}],
                        hold_capacity_per_hour=hold_cap,
                        gap_timeout_ms=400,
                    )
                    start["config"]["rules"]["version"] = "EVEN" if is_even else "ODD"
                    assert (await client.post("/decide", json=start)).status_code == 200

                    # Send seq 2..6 in reverse order!
                    ev2 = make_transfer(sid, 2, "2026-12-10T22:01:00+06:00", account_id="A-1", amount=6000, cp_account_id="X-SHARED")
                    ev3 = _make_verdict(sid, 3, "2026-12-10T22:02:00+06:00", ref_seq=2, verdict="FRAUD" if is_even else "LEGIT")
                    ev4 = make_transfer(sid, 4, "2026-12-10T22:03:00+06:00", account_id="A-1", amount=2000, cp_account_id="X-SHARED")
                    ev5 = _make_salary_credit(sid, 5, "2026-12-10T22:04:00+06:00", account_id="A-1", amount=1000)
                    ev6 = make_transfer(sid, 6, "2026-12-10T22:05:00+06:00", account_id="A-1", amount=3000, cp_account_id="X-CLEAN")

                    resps = await asyncio.gather(
                        *(client.post("/decide", json=ev) for ev in (ev6, ev5, ev4, ev3, ev2))
                    )
                    by_seq = {ev["seq"]: r.json() for ev, r in zip((ev6, ev5, ev4, ev3, ev2), resps)}

                    if is_even:
                        if hold_cap == 0:
                            assert by_seq[2]["decision"] == "APPROVE"
                            assert by_seq[2]["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
                            assert by_seq[2]["balance_after"] == opening - 6000
                            expected_bal_after_4 = opening - 6000
                        else:
                            assert by_seq[2]["decision"] == "HOLD"
                            assert by_seq[2]["balance_after"] == opening - 6000
                            expected_bal_after_4 = opening  # FRAUD verdict released hold
                        # FRAUD verdict on TRANSFER seq=2 marked X-SHARED confirmed_fraud!
                        assert by_seq[4]["decision"] == "DECLINE"
                        assert by_seq[4]["reason_codes"] == ["MULE_ACTIVITY"]
                        assert by_seq[5]["balance_after"] == expected_bal_after_4 + 1000
                        assert by_seq[6]["decision"] == "APPROVE"
                        assert by_seq[6]["balance_after"] == expected_bal_after_4 + 1000 - 3000
                    else:
                        # Odd: seq=2 froze A-1, verdict=LEGIT on DECLINE does not mark confirmed_fraud.
                        assert by_seq[2]["decision"] == "DECLINE"
                        assert by_seq[2]["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]
                        assert by_seq[4]["reason_codes"] == ["ACCOUNT_FROZEN"]
                        assert by_seq[5]["decision"] == "APPROVE"
                        assert by_seq[5]["balance_after"] == opening + 1000
                        assert by_seq[6]["reason_codes"] == ["ACCOUNT_FROZEN"]

                await asyncio.gather(*(_run_session(i) for i in range(10)))
        finally:
            app.state.engine.close()

    asyncio.run(_run())


def test_concurrent_rush_with_ooo_duplicates_and_400_noise() -> None:
    """25 shuffled events + 10 duplicate replays + 8 invalid 400 requests in one concurrent gather stay completely consistent."""

    async def _run() -> None:
        app = create_app()
        try:
            async with _client(app) as client:
                sid = "S-RUSH-NOISE"
                await client.post(
                    "/decide",
                    json=make_session_start(
                        sid,
                        accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 100000}],
                        gap_timeout_ms=500,
                    ),
                )

                valid_events = [
                    make_transfer(sid, s, f"2026-12-10T22:00:{s:02d}+06:00", amount=2000)
                    for s in range(2, 27)
                ]
                dups = valid_events[:10]
                bad_bodies: list[bytes] = [
                    b"{not-json",
                    json.dumps(make_transfer(sid, 2, "2026-12-10T22:00:02+06:00", account_id="A-NOPE")).encode(),
                    json.dumps({**valid_events[0], "seq": 0}).encode(),
                    json.dumps({**valid_events[1], "type": "BOGUS"}).encode(),
                    json.dumps({**valid_events[2], "amount": -5}).encode(),
                    json.dumps({**valid_events[3], "ts": "2026-12-10T22:00:05"}).encode(),
                    b"[]",
                    json.dumps(make_transfer("S-NO-SUCH", 2, "2026-12-10T22:00:02+06:00")).encode(),
                ]

                shuffled = list(valid_events) + list(dups)
                random.Random(2026).shuffle(shuffled)

                async def _send_json(ev: dict[str, Any]) -> tuple[str, int, int, dict[str, Any]]:
                    r = await client.post("/decide", json=ev)
                    return ("valid", ev["seq"], r.status_code, r.json())

                async def _send_raw(raw: bytes) -> tuple[str, int, int, dict[str, Any]]:
                    r = await client.post("/decide", content=raw, headers={"Content-Type": "application/json"})
                    return ("bad", -1, r.status_code, r.json())

                results = await asyncio.gather(
                    *(_send_json(ev) for ev in shuffled),
                    *(_send_raw(raw) for raw in bad_bodies),
                )

                bad_resps = [r for r in results if r[0] == "bad"]
                assert all(code == 400 for _, _, code, _ in bad_resps)

                good_resps = [r for r in results if r[0] == "valid"]
                assert all(code == 200 for _, _, code, _ in good_resps)
                seen_by_seq: dict[int, list[dict[str, Any]]] = {}
                for _, seq, _, body in good_resps:
                    seen_by_seq.setdefault(seq, []).append(body)

                for seq in range(2, 27):
                    bodies = seen_by_seq[seq]
                    assert all(b == bodies[0] for b in bodies)
                    assert bodies[0]["balance_after"] == 100000 - (seq - 1) * 2000
        finally:
            app.state.engine.close()

    asyncio.run(_run())


def test_concurrent_session_start_race_identical_and_mismatched() -> None:
    """8 concurrent SESSION_START requests (5 identical, 3 mismatched) invoke compiler once and reject mismatches."""

    async def _run() -> None:
        compiler = DelayedSpyCompiler(
            initial=build_night_0_initial_ruleset(),
            start_delay_s=0.05,
        )
        app = create_app(compiler=compiler)
        try:
            async with _client(app) as client:
                sid = "S-START-RACE"
                ev1 = make_session_start(sid, gap_timeout_ms=200)
                ev1_bad = make_session_start(sid, gap_timeout_ms=999)

                t_first = asyncio.create_task(client.post("/decide", json=ev1))
                await asyncio.sleep(0.01)

                others = await asyncio.gather(
                    *(client.post("/decide", json=ev1) for _ in range(4)),
                    *(client.post("/decide", json=ev1_bad) for _ in range(3)),
                )
                r_first = await t_first

                assert r_first.status_code == 200
                identical_resps = others[:4]
                mismatch_resps = others[4:]
                assert all(r.status_code == 200 and r.json() == r_first.json() for r in identical_resps)
                assert all(r.status_code == 409 and r.json() == {"error": "PAYLOAD_MISMATCH"} for r in mismatch_resps)
                assert compiler.start_calls == 1
        finally:
            app.state.engine.close()

    asyncio.run(_run())


# ===========================================================================
# 5. End-to-End Multi-Rule Full-Night Fraud Attack Simulations
# ===========================================================================


def _build_full_night_rulesets() -> tuple[CompiledRuleset, CompiledRuleset]:
    r_ato = CompiledRule(
        id="R-ATO-01",
        priority=10,
        enabled=True,
        when={
            "all": [
                {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
                {"fact": "f.mins_since_device_change", "op": "lte", "value": 60},
                {"fact": "f.mins_since_reset", "op": "lte", "value": 60},
                {"fact": "f.failed_logins_30m", "op": "gte", "value": 2},
                {"fact": "counterparty.is_new", "op": "eq", "value": True},
            ]
        },
        then=RuleOutcome("DECLINE", "ACCOUNT_TAKEOVER", freeze=True),
        stop=True,
    )
    r_mule_confirmed = CompiledRule(
        id="R-MULE-00",
        priority=5,
        enabled=True,
        when={"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True},
        then=RuleOutcome("DECLINE", "MULE_ACTIVITY", freeze=False),
        stop=True,
    )
    r_mule_fan_in = CompiledRule(
        id="R-MULE-01",
        priority=20,
        enabled=True,
        when={"fact": "f.senders_to_cp_60m", "op": "gte", "value": 2},
        then=RuleOutcome("HOLD", "MULE_ACTIVITY"),
        stop=False,
    )
    r_scam = CompiledRule(
        id="R-SCAM-01",
        priority=30,
        enabled=True,
        when={
            "all": [
                {"fact": "event.customer.age_band", "op": "eq", "value": "60+"},
                {"fact": "counterparty.mins_since_beneficiary_add", "op": "lte", "value": 30},
                {"fact": "event.memo", "op": "contains_any", "value": ["lottery", "urgent"]},
            ]
        },
        then=RuleOutcome("HOLD", "SOCIAL_ENGINEERING_SCAM"),
        stop=False,
    )
    r_card = CompiledRule(
        id="R-CARD-01",
        priority=40,
        enabled=True,
        when={
            "all": [
                {"fact": "event.entry_mode", "op": "eq", "value": "ONLINE"},
                {"fact": "f.small_card_10m", "op": "gte", "value": 3},
                {"fact": "event.amount", "op": "gte", "value": 5000},
            ]
        },
        then=RuleOutcome("DECLINE", "CARD_TESTING", freeze=False),
        stop=True,
    )
    r_dormant = CompiledRule(
        id="R-DORM-01",
        priority=50,
        enabled=True,
        when={
            "all": [
                {"fact": "event.customer.last_active_days", "op": "gte", "value": 180},
                {"fact": "txn.geo_is_home", "op": "eq", "value": False},
                {"fact": "event.amount", "op": "gte", "value": 10000},
            ]
        },
        then=RuleOutcome("HOLD", "DORMANT_REACTIVATION"),
        stop=False,
    )

    initial = CompiledRuleset(
        version="R-NIGHT-1",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=(r_ato, r_mule_confirmed, r_mule_fan_in, r_scam, r_card, r_dormant),
    )

    # Mid-night update lowers small_card_10m threshold from 3 to 2 and adds MFS multi-agent mule rule.
    r_card_tight = CompiledRule(
        id="R-CARD-01",
        priority=40,
        enabled=True,
        when={
            "all": [
                {"fact": "event.entry_mode", "op": "eq", "value": "ONLINE"},
                {"fact": "f.small_card_10m", "op": "gte", "value": 2},
                {"fact": "event.amount", "op": "gte", "value": 5000},
            ]
        },
        then=RuleOutcome("DECLINE", "CARD_TESTING", freeze=False),
        stop=True,
    )
    r_mfs_mule = CompiledRule(
        id="R-MULE-02",
        priority=25,
        enabled=True,
        when={"fact": "f.agents_90m", "op": "gte", "value": 3},
        then=RuleOutcome("HOLD", "MULE_ACTIVITY"),
        stop=False,
    )
    updated = CompiledRuleset(
        version="R-NIGHT-2",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=(r_ato, r_mule_confirmed, r_mule_fan_in, r_mfs_mule, r_scam, r_card_tight, r_dormant),
    )
    return initial, updated


def test_full_night_all_5_fraud_families_with_updates_ooo_dups_400s_verdicts() -> None:
    """Full-night simulation combining all 5 fraud families, mid-night RULES_UPDATEs (200 & 422), OOO waves, dups, 400s, and verdicts."""
    initial_rs, updated_rs = _build_full_night_rulesets()

    async def _run() -> None:
        compiler = StaticTestCompiler(
            initial=initial_rs,
            updates=[CompilationError("bad patch"), updated_rs],
        )
        app = create_app(compiler=compiler)
        try:
            async with _client(app) as client:
                sid = "S-FULL-NIGHT"
                c1 = make_customer("C-1", segment="SALARIED")
                c2 = make_customer("C-2", segment="BUSINESS")
                c3 = make_customer("C-3", segment="ELDERLY", age_band="60+")
                c4 = make_customer("C-4", segment="GENERAL")
                c5 = make_customer("C-5", segment="GENERAL", last_active_days=240, home_geo="Sylhet")

                accounts = [
                    {"account_id": "A-1", "customer_id": "C-1", "balance": 100000},
                    {"account_id": "A-2", "customer_id": "C-2", "balance": 100000},
                    {"account_id": "A-3", "customer_id": "C-3", "balance": 100000},
                    {"account_id": "A-4", "customer_id": "C-4", "balance": 100000},
                    {"account_id": "A-5", "customer_id": "C-5", "balance": 100000},
                ]
                await client.post("/decide", json=make_session_start(sid, accounts=accounts, hold_capacity_per_hour=5, gap_timeout_ms=500))

                # 1) ACCOUNT_TAKEOVER (OOO wave seq=2..7 arriving reversed)
                ato_wave = [
                    _make_sim_swap(sid, 2, "2026-12-10T22:01:00+06:00", customer=c1),
                    _make_device_change(sid, 3, "2026-12-10T22:02:00+06:00", customer=c1),
                    _make_password_reset(sid, 4, "2026-12-10T22:03:00+06:00", customer=c1),
                    _make_login(sid, 5, "2026-12-10T22:04:00+06:00", customer=c1, success=False),
                    _make_login(sid, 6, "2026-12-10T22:05:00+06:00", customer=c1, success=False),
                    make_transfer(sid, 7, "2026-12-10T22:06:00+06:00", account_id="A-1", customer=c1, amount=20000, cp_account_id="X-ATO"),
                ]
                r_ato_list = await asyncio.gather(*(client.post("/decide", json=ev) for ev in reversed(ato_wave)))
                by_seq = {ev["seq"]: r.json() for ev, r in zip(reversed(ato_wave), r_ato_list)}
                assert by_seq[7]["decision"] == "DECLINE"
                assert by_seq[7]["reason_codes"] == ["ACCOUNT_TAKEOVER"]
                assert by_seq[7]["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]

                # Frozen A-1 still accepts SALARY_CREDIT (seq=8), rejects MFS_CASHOUT (seq=9).
                r8 = await client.post("/decide", json=_make_salary_credit(sid, 8, "2026-12-10T22:07:00+06:00", account_id="A-1", customer=c1, amount=15000))
                assert r8.json()["balance_after"] == 115000
                r9 = await client.post("/decide", json=_make_mfs_cashout(sid, 9, "2026-12-10T22:08:00+06:00", account_id="A-1", customer=c1, amount=1000))
                assert r9.json()["reason_codes"] == ["ACCOUNT_FROZEN"]

                # Inject 400 noise mid-night -> must NOT consume seq=10!
                bad_json = await client.post("/decide", content=b"{bad", headers={"Content-Type": "application/json"})
                assert bad_json.status_code == 400 and bad_json.json() == {"error": "MALFORMED_JSON"}
                bad_acc = await client.post("/decide", json=make_transfer(sid, 10, "2026-12-10T22:09:00+06:00", account_id="A-NOPE"))
                assert bad_acc.status_code == 400 and bad_acc.json() == {"error": "UNKNOWN_ACCOUNT"}

                # 2) MULE_ACTIVITY fan-in + ANALYST_VERDICT FRAUD -> confirmed_fraud_payees
                r10 = await client.post("/decide", json=make_transfer(sid, 10, "2026-12-10T22:10:00+06:00", account_id="A-2", customer=c2, amount=5000, cp_account_id="X-MULE"))
                assert r10.json()["decision"] == "APPROVE"
                r11 = await client.post("/decide", json=make_transfer(sid, 11, "2026-12-10T22:11:00+06:00", account_id="A-4", customer=c4, amount=8000, cp_account_id="X-MULE"))
                assert r11.json()["decision"] == "HOLD" and r11.json()["reason_codes"] == ["MULE_ACTIVITY"]
                assert r11.json()["balance_after"] == 92000

                # 3) SOCIAL_ENGINEERING_SCAM (ELDERLY + BENEFICIARY_ADD + urgent memo + INTERNAL HOLD -> VERDICT LEGIT)
                await client.post("/decide", json=_make_beneficiary_add(sid, 12, "2026-12-10T22:12:00+06:00", customer=c3, cp_account_id="A-2"))
                r13 = await client.post(
                    "/decide",
                    json=make_transfer(
                        sid, 13, "2026-12-10T22:15:00+06:00",
                        account_id="A-3", customer=c3, amount=12000, rail="INTERNAL",
                        cp_account_id="A-2", memo="Urgent Lottery Fee",
                    ),
                )
                assert r13.json()["decision"] == "HOLD" and r13.json()["reason_codes"] == ["SOCIAL_ENGINEERING_SCAM"]
                assert r13.json()["balance_after"] == 88000

                # OOO wave spanning VERDICT FRAUD (seq=14 on 11), VERDICT LEGIT (seq=15 on 13), and subsequent X-MULE transfer (seq=16)
                ev14 = _make_verdict(sid, 14, "2026-12-10T22:16:00+06:00", ref_seq=11, verdict="FRAUD")
                ev15 = _make_verdict(sid, 15, "2026-12-10T22:17:00+06:00", ref_seq=13, verdict="LEGIT")
                ev16 = make_transfer(sid, 16, "2026-12-10T22:18:00+06:00", account_id="A-4", customer=c4, amount=4000, cp_account_id="X-MULE")
                r16, r15, r14 = await asyncio.gather(
                    client.post("/decide", json=ev16),
                    client.post("/decide", json=ev15),
                    client.post("/decide", json=ev14),
                )
                assert r14.json()["decision"] == "ACK"
                assert r15.json()["decision"] == "ACK"
                # A-4 got 8000 released from seq=11 (back to 100000), then seq=16 hit R-MULE-00 (confirmed_fraud) -> DECLINE.
                assert r16.json()["decision"] == "DECLINE"
                assert r16.json()["matched_rules"] == ["R-MULE-00"]
                assert r16.json()["balance_after"] == 100000

                # 4) Failed RULES_UPDATE (422) at seq=17, then CARD_TESTING check under old threshold (2 small txns NOT enough yet!), then valid RULES_UPDATE at seq=21
                r17 = await client.post("/decide", json=_make_rules_update(sid, 17, "2026-12-10T22:20:00+06:00", version="R-BROKEN"))
                assert r17.status_code == 422

                await client.post("/decide", json=_make_card_txn(sid, 18, "2026-12-10T22:21:00+06:00", account_id="A-4", customer=c4, amount=50, card_id="CARD-9"))
                await client.post("/decide", json=_make_card_txn(sid, 19, "2026-12-10T22:22:00+06:00", account_id="A-4", customer=c4, amount=75, card_id="CARD-9"))
                r20 = await client.post("/decide", json=_make_card_txn(sid, 20, "2026-12-10T22:23:00+06:00", account_id="A-4", customer=c4, amount=6000, card_id="CARD-9"))
                assert r20.json()["decision"] == "APPROVE"  # old threshold needed 3 small txns

                r21 = await client.post("/decide", json=_make_rules_update(sid, 21, "2026-12-10T22:24:00+06:00", version="R-NIGHT-2"))
                assert r21.status_code == 200

                # Now under R-NIGHT-2, 2 small card txns suffice -> seq=22 hits CARD_TESTING DECLINE!
                r22 = await client.post("/decide", json=_make_card_txn(sid, 22, "2026-12-10T22:25:00+06:00", account_id="A-4", customer=c4, amount=6000, card_id="CARD-9"))
                assert r22.json()["decision"] == "DECLINE"
                assert r22.json()["reason_codes"] == ["CARD_TESTING"]

                # Replay pre-update seq=20 -> still returns original APPROVE!
                r20_dup = await client.post("/decide", json=_make_card_txn(sid, 20, "2026-12-10T22:23:00+06:00", account_id="A-4", customer=c4, amount=6000, card_id="CARD-9"))
                assert r20_dup.json() == r20.json()

                # 5) DORMANT_REACTIVATION on C-5 from Dhaka (home_geo="Sylhet")
                r23 = await client.post(
                    "/decide",
                    json=make_transfer(sid, 23, "2026-12-10T22:26:00+06:00", account_id="A-5", customer=c5, amount=15000, geo="Dhaka"),
                )
                assert r23.json()["decision"] == "HOLD"
                assert r23.json()["reason_codes"] == ["DORMANT_REACTIVATION"]

                r24 = await client.post("/decide", json=_make_session_end(sid, 24, "2026-12-10T23:00:00+06:00"))
                assert r24.status_code == 200 and r24.json()["decision"] == "ACK"
        finally:
            app.state.engine.close()

    asyncio.run(_run())


def test_full_night_multi_rule_priority_tiebreak_stop_and_freeze() -> None:
    """Tests priority/id tie-breaking, severity maxing, reason_codes ordering, stop=True short-circuit, and freeze scoping."""
    ruleset = CompiledRuleset(
        version="R-TIE",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=(
            # Same priority=10 -> id code-point order: R-B before R-C
            CompiledRule("R-C", 10, True, {"fact": "event.amount", "op": "gte", "value": 1000}, RuleOutcome("HOLD", "CARD_TESTING"), stop=False),
            CompiledRule("R-B", 10, True, {"fact": "event.amount", "op": "gte", "value": 1000}, RuleOutcome("APPROVE", "NONE"), stop=False),
            CompiledRule("R-D", 20, True, {"fact": "event.amount", "op": "gte", "value": 5000}, RuleOutcome("DECLINE", "MULE_ACTIVITY", freeze=False), stop=False),
            CompiledRule("R-E", 30, True, {"fact": "event.amount", "op": "gte", "value": 5000}, RuleOutcome("HOLD", "DORMANT_REACTIVATION"), stop=True),
            CompiledRule("R-F-STOPPED", 40, True, {"fact": "event.amount", "op": "gte", "value": 5000}, RuleOutcome("DECLINE", "ACCOUNT_TAKEOVER", freeze=True), stop=True),
        ),
    )

    async def _run() -> None:
        app = create_app(compiler=StaticTestCompiler(initial=ruleset))
        try:
            async with _client(app) as client:
                sid = "S-TIE"
                await client.post("/decide", json=make_session_start(sid))

                # seq=2: matches R-B (APPROVE, NONE), R-C (HOLD, CARD_TESTING), R-D (DECLINE, freeze=False), R-E (HOLD, stop=True).
                # R-F-STOPPED (freeze=True) is NOT reached because R-E stopped evaluation!
                r2 = await client.post("/decide", json=make_transfer(sid, 2, "2026-12-10T22:01:00+06:00", amount=6000))
                b2 = r2.json()
                assert b2["decision"] == "DECLINE"
                assert b2["matched_rules"] == ["R-B", "R-C", "R-D", "R-E"]
                assert b2["reason_codes"] == ["MULE_ACTIVITY"]
                assert b2["actions"] == []  # freeze=False because R-F-STOPPED did not run

                # Account A-1 is NOT frozen, so seq=3 (amount=1500) hits R-B and R-C -> HOLD CARD_TESTING.
                r3 = await client.post("/decide", json=make_transfer(sid, 3, "2026-12-10T22:02:00+06:00", amount=1500))
                b3 = r3.json()
                assert b3["decision"] == "HOLD"
                assert b3["matched_rules"] == ["R-B", "R-C"]
                assert b3["reason_codes"] == ["CARD_TESTING"]
                assert b3["balance_after"] == 98500
        finally:
            app.state.engine.close()

    asyncio.run(_run())


def test_full_night_hold_capacity_overflow_across_dhaka_hour_boundary() -> None:
    """Hold capacity buckets by Dhaka hour (including UTC Z equivalence), overflows to APPROVE HOLD_CAPACITY_EXCEEDED, and resets at next hour."""
    ruleset = CompiledRuleset(
        version="R-HCAP",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=(
            CompiledRule("R-HOLD-ALL", 10, True, {"fact": "event.amount", "op": "gte", "value": 1000}, RuleOutcome("HOLD", "MULE_ACTIVITY"), stop=True),
        ),
    )

    async def _run() -> None:
        app = create_app(compiler=StaticTestCompiler(initial=ruleset))
        try:
            async with _client(app) as client:
                sid = "S-HCAP"
                await client.post("/decide", json=make_session_start(sid, hold_capacity_per_hour=2))

                # 22:55+06:00 and 16:58Z (= 22:58+06:00) share Dhaka hour 22!
                r2 = await client.post("/decide", json=make_transfer(sid, 2, "2026-12-10T22:55:00+06:00", amount=5000))
                r3 = await client.post("/decide", json=make_transfer(sid, 3, "2026-12-10T16:58:00Z", amount=5000))
                assert r2.json()["decision"] == "HOLD"
                assert r3.json()["decision"] == "HOLD"

                # 3rd HOLD in hour 22 -> overflows to APPROVE with HOLD_CAPACITY_EXCEEDED and preserves matched_rules!
                r4 = await client.post("/decide", json=make_transfer(sid, 4, "2026-12-10T22:59:59+06:00", amount=5000))
                assert r4.json()["decision"] == "APPROVE"
                assert r4.json()["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
                assert r4.json()["matched_rules"] == ["R-HOLD-ALL"]
                assert r4.json()["balance_after"] == 85000

                # Resolving seq=2 via VERDICT does NOT free hour-22 hold capacity.
                await client.post("/decide", json=_make_verdict(sid, 5, "2026-12-10T22:59:59+06:00", ref_seq=2, verdict="FRAUD"))
                r6 = await client.post("/decide", json=make_transfer(sid, 6, "2026-12-10T22:59:59+06:00", amount=5000))
                assert r6.json()["decision"] == "APPROVE"
                assert r6.json()["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]

                # Next Dhaka hour 23 (17:01Z == 23:01+06:00) has fresh capacity of 2.
                r7 = await client.post("/decide", json=make_transfer(sid, 7, "2026-12-10T17:01:00Z", amount=5000))
                assert r7.json()["decision"] == "HOLD"
                assert r7.json()["reason_codes"] == ["MULE_ACTIVITY"]
        finally:
            app.state.engine.close()

    asyncio.run(_run())


def test_full_night_midnight_rules_update_replaces_defaults_and_disabled_rules() -> None:
    """Mid-night RULES_UPDATE replaces default decision/reason, ignores disabled rules, and preserves pre-update cache."""
    rs1 = build_night_0_initial_ruleset()
    rs2 = CompiledRuleset(
        version="R-2",
        default_decision="HOLD",
        default_reason="SOCIAL_ENGINEERING_SCAM",
        rules=(
            CompiledRule("R-DISABLED", 1, False, {"fact": "event.amount", "op": "gte", "value": 1}, RuleOutcome("DECLINE", "CARD_TESTING", freeze=True), stop=True),
        ),
    )

    async def _run() -> None:
        app = create_app(compiler=StaticTestCompiler(initial=rs1, updates=[rs2]))
        try:
            async with _client(app) as client:
                sid = "S-RU-DEF"
                await client.post("/decide", json=make_session_start(sid, hold_capacity_per_hour=1))

                ev2 = make_transfer(sid, 2, "2026-12-10T22:01:00+06:00", amount=5000)
                r2 = await client.post("/decide", json=ev2)
                assert r2.json()["decision"] == "APPROVE"
                assert r2.json()["reason_codes"] == ["NONE"]

                ru = await client.post("/decide", json=_make_rules_update(sid, 3, "2026-12-10T22:02:00+06:00"))
                assert ru.status_code == 200

                # R-DISABLED must NOT match; default HOLD (SOCIAL_ENGINEERING_SCAM) applies and consumes hold capacity!
                r4 = await client.post("/decide", json=make_transfer(sid, 4, "2026-12-10T22:03:00+06:00", amount=5000))
                assert r4.json()["decision"] == "HOLD"
                assert r4.json()["reason_codes"] == ["SOCIAL_ENGINEERING_SCAM"]
                assert r4.json()["matched_rules"] == []

                # Next default HOLD overflows capacity -> APPROVE HOLD_CAPACITY_EXCEEDED.
                r5 = await client.post("/decide", json=make_transfer(sid, 5, "2026-12-10T22:04:00+06:00", amount=5000))
                assert r5.json()["decision"] == "APPROVE"
                assert r5.json()["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]

                # Replay pre-update seq=2 -> original APPROVE NONE.
                r2_rep = await client.post("/decide", json=ev2)
                assert r2_rep.json() == r2.json()
        finally:
            app.state.engine.close()

    asyncio.run(_run())


def test_full_night_cross_rail_and_internal_hold_verdict_idempotency() -> None:
    """INTERNAL vs external rail HOLD resolution, double-verdict safety on same ref_seq, and REMITTANCE_IN inflow."""
    ruleset = CompiledRuleset(
        version="R-RAILS",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=(
            CompiledRule("R-HOLD-10K", 10, True, {"fact": "event.amount", "op": "eq", "value": 10000}, RuleOutcome("HOLD", "MULE_ACTIVITY"), stop=True),
        ),
    )

    async def _run() -> None:
        app = create_app(compiler=StaticTestCompiler(initial=ruleset))
        try:
            async with _client(app) as client:
                sid = "S-RAILS"
                await client.post(
                    "/decide",
                    json=make_session_start(
                        sid,
                        accounts=[
                            {"account_id": "A-1", "customer_id": "C-1", "balance": 50000},
                            {"account_id": "A-2", "customer_id": "C-2", "balance": 1000},
                        ],
                    ),
                )

                # seq=2: INTERNAL HOLD 10k from A-1 -> A-2 (A-1=40k, A-2 still 1k until LEGIT verdict)
                r2 = await client.post("/decide", json=make_transfer(sid, 2, "2026-12-10T22:01:00+06:00", amount=10000, rail="INTERNAL", cp_account_id="A-2"))
                assert r2.json()["decision"] == "HOLD" and r2.json()["balance_after"] == 40000

                # Check A-2 balance before verdict: attempt 2000 -> INSUFFICIENT_FUNDS (balance 1000).
                r3 = await client.post("/decide", json=make_transfer(sid, 3, "2026-12-10T22:02:00+06:00", account_id="A-2", customer=make_customer("C-2"), amount=2000))
                assert r3.json()["reason_codes"] == ["INSUFFICIENT_FUNDS"]

                # seq=4: VERDICT LEGIT on seq=2 -> A-2 credited 10k (now 11k).
                await client.post("/decide", json=_make_verdict(sid, 4, "2026-12-10T22:03:00+06:00", ref_seq=2, verdict="LEGIT"))

                # seq=5: Second verdict (FRAUD) on already-resolved seq=2 -> must NOT double-release or corrupt balances!
                await client.post("/decide", json=_make_verdict(sid, 5, "2026-12-10T22:04:00+06:00", ref_seq=2, verdict="FRAUD"))

                # seq=6: RTGS HOLD 10k on A-1 -> bal=30k, then LEGIT verdict at seq=7 -> no double debit, A-1 stays 30k.
                r6 = await client.post("/decide", json=make_transfer(sid, 6, "2026-12-10T22:05:00+06:00", amount=10000, rail="RTGS", cp_account_id="X-EXT"))
                assert r6.json()["balance_after"] == 30000
                await client.post("/decide", json=_make_verdict(sid, 7, "2026-12-10T22:06:00+06:00", ref_seq=6, verdict="LEGIT"))

                # seq=8: REMITTANCE_IN +5000 on A-1 -> bal=35k; seq=9: A-2 transfers 11k -> bal=0.
                r8 = await client.post("/decide", json=_make_remittance_in(sid, 8, "2026-12-10T22:07:00+06:00", account_id="A-1", amount=5000))
                assert r8.json()["balance_after"] == 35000
                r9 = await client.post("/decide", json=make_transfer(sid, 9, "2026-12-10T22:08:00+06:00", account_id="A-2", customer=make_customer("C-2"), amount=11000, rail="BEFTN"))
                assert r9.json()["decision"] == "APPROVE" and r9.json()["balance_after"] == 0
        finally:
            app.state.engine.close()

    asyncio.run(_run())


def test_full_night_ooo_gap_timeout_mid_attack_and_400_noise() -> None:
    """Full night with an intentional dropped SIM_SWAP (gap timeout 70ms), OOO wave, 400 injection, and RULES_UPDATE."""
    initial_rs, updated_rs = _build_full_night_rulesets()

    async def _run() -> None:
        app = create_app(compiler=StaticTestCompiler(initial=initial_rs, updates=[updated_rs]))
        try:
            async with _client(app) as client:
                sid = "S-NIGHT-GAP"
                c1 = make_customer("C-1")
                await client.post("/decide", json=make_session_start(sid, gap_timeout_ms=70))

                # Drop seq=2 (SIM_SWAP); send seq=3..7 OOO -> after 70ms gap timeout, drains 3..7.
                # Because SIM_SWAP was dropped, seq=7 TRANSFER does NOT trigger R-ATO-01!
                ev3 = _make_device_change(sid, 3, "2026-12-10T22:02:00+06:00", customer=c1)
                ev4 = _make_password_reset(sid, 4, "2026-12-10T22:03:00+06:00", customer=c1)
                ev5 = _make_login(sid, 5, "2026-12-10T22:04:00+06:00", customer=c1, success=False)
                ev6 = _make_login(sid, 6, "2026-12-10T22:05:00+06:00", customer=c1, success=False)
                ev7 = make_transfer(sid, 7, "2026-12-10T22:06:00+06:00", amount=25000, cp_account_id="X-NEW")

                resps = await asyncio.gather(*(client.post("/decide", json=ev) for ev in (ev7, ev6, ev5, ev4, ev3)))
                by_seq = {ev["seq"]: r.json() for ev, r in zip((ev7, ev6, ev5, ev4, ev3), resps)}
                assert by_seq[7]["decision"] == "APPROVE"
                assert by_seq[7]["facts"]["f.mins_since_sim_swap"] is None
                assert by_seq[7]["balance_after"] == 75000

                # Late SIM_SWAP at seq=2 -> 409 STALE_SEQ.
                r_late = await client.post("/decide", json=_make_sim_swap(sid, 2, "2026-12-10T22:01:00+06:00", customer=c1))
                assert r_late.status_code == 409 and r_late.json() == {"error": "STALE_SEQ"}

                # Inject invalid 400 + RULES_UPDATE + MFS_CASHOUT across 3 agents (R-MULE-02).
                bad = await client.post("/decide", json={"session_id": sid, "seq": 8, "type": "LOGIN", "ts": "2026-12-10T22:07:00+06:00", "received_at": "2026-12-10T22:07:00+06:00"})
                assert bad.status_code == 400

                assert (await client.post("/decide", json=_make_rules_update(sid, 8, "2026-12-10T22:07:00+06:00"))).status_code == 200
                await client.post("/decide", json=_make_mfs_cashout(sid, 9, "2026-12-10T22:08:00+06:00", agent_id="AG-1", amount=1000))
                await client.post("/decide", json=_make_mfs_cashout(sid, 10, "2026-12-10T22:09:00+06:00", agent_id="AG-2", amount=1000))
                r11 = await client.post("/decide", json=_make_mfs_cashout(sid, 11, "2026-12-10T22:10:00+06:00", agent_id="AG-3", amount=1000))
                assert r11.json()["decision"] == "HOLD"
                assert r11.json()["matched_rules"] == ["R-MULE-02"]
                assert r11.json()["facts"]["f.agents_90m"] == 3
        finally:
            app.state.engine.close()

    asyncio.run(_run())


def test_full_night_feature_window_boundaries_and_tz_normalization_ooo() -> None:
    """Inclusive [t-W, t] window boundaries, floor-minute mins_since, and mixed timezones normalized to Dhaka in an OOO wave."""
    ruleset = CompiledRuleset(
        version="R-WIN",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=(
            CompiledRule(
                id="R-WIN-OUT",
                priority=10,
                enabled=True,
                when={
                    "all": [
                        {"fact": "txn.hour", "op": "eq", "value": 23},
                        {"fact": "f.out_count_10m", "op": "eq", "value": 1},
                        {"fact": "f.mins_since_sim_swap", "op": "eq", "value": 10},
                    ]
                },
                then=RuleOutcome("HOLD", "ACCOUNT_TAKEOVER"),
                stop=True,
            ),
        ),
    )

    async def _run() -> None:
        app = create_app(compiler=StaticTestCompiler(initial=ruleset))
        try:
            async with _client(app) as client:
                sid = "S-WIN-TZ"
                await client.post("/decide", json=make_session_start(sid, gap_timeout_ms=500))

                # seq=2: SIM_SWAP at 22:50:00+06:00
                # seq=3: TRANSFER at 22:50:59+06:00 (outside 10m window for 23:01:00! delta=601s > 600s)
                # seq=4: TRANSFER at 17:00:00Z (= 23:00:00+06:00; inside 10m window for 23:01:00 -> delta=60s <= 600s)
                # seq=5: TRANSFER at 12:01:00-05:00 (= 23:01:00+06:00! mins_since_sim_swap = 11 -> wait, let's use 23:00:59+06:00 => delta=659s // 60 == 10!)
                # Wait: 23:00:59+06:00 == 12:00:59-05:00! At 23:00:59+06:00:
                #   - txn.hour == 23
                #   - seq=3 (22:50:59) delta = 600s == 10*60 -> INCLUDED!
                #   - Wait: let's make seq=3 at 22:50:58+06:00 (delta=601s -> EXCLUDED!) and seq=4 at 17:00:00Z (=23:00:00+06:00, delta=59s -> INCLUDED!)
                ev2 = _make_sim_swap(sid, 2, "2026-12-10T22:50:00+06:00")
                ev3 = make_transfer(sid, 3, "2026-12-10T22:50:58+06:00", amount=1000)
                ev4 = make_transfer(sid, 4, "2026-12-10T17:00:00Z", amount=1000)
                ev5 = make_transfer(sid, 5, "2026-12-10T12:00:59-05:00", amount=5000)

                resps = await asyncio.gather(*(client.post("/decide", json=ev) for ev in (ev5, ev4, ev3, ev2)))
                by_seq = {ev["seq"]: r.json() for ev, r in zip((ev5, ev4, ev3, ev2), resps)}
                assert by_seq[5]["facts"]["txn.hour"] == 23
                assert by_seq[5]["facts"]["f.out_count_10m"] == 1
                assert by_seq[5]["facts"]["f.mins_since_sim_swap"] == 10
                assert by_seq[5]["decision"] == "HOLD"
                assert by_seq[5]["matched_rules"] == ["R-WIN-OUT"]
        finally:
            app.state.engine.close()

    asyncio.run(_run())
