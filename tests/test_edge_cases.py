"""Exceptional edge-case tests across validation, sequencing, features, rules, and ledger."""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any

import httpx

from night_watch.app import create_app
from night_watch.features import HistoryStore, compute_builtin_fact, compute_feature
from night_watch.models import CompiledRule, CompiledRuleset, DHAKA_TZ, HistoryEvent, RuleOutcome
from night_watch.rule_compiler import RuleCompiler, build_night_0_initial_ruleset
from night_watch.rule_engine import evaluate_condition
from tests.helpers import StaticTestCompiler, make_customer, make_session_start, make_transfer


class SlowStartCompiler(RuleCompiler):
    """Simulates async compilation delay to test concurrent in-flight deduplication."""

    def __init__(self, delay_s: float = 0.08) -> None:
        self.delay_s = delay_s
        self.start_calls = 0

    async def compile_initial_ruleset(
        self, raw_ruleset: dict[str, Any]
    ) -> CompiledRuleset:
        self.start_calls += 1
        await asyncio.sleep(self.delay_s)
        return build_night_0_initial_ruleset()

    async def compile_ruleset_update(
        self, raw_ruleset: dict[str, Any], current_ruleset: CompiledRuleset
    ) -> CompiledRuleset:
        await asyncio.sleep(self.delay_s)
        return current_ruleset


def test_analyst_verdict_exceptional_cases() -> None:
    """FRAUD on declined/approved TRANSFER sets confirmed_fraud; verdict on non-money/future/dropped is safe; release into frozen works."""
    ruleset = CompiledRuleset(
        version="R-EDGE",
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
                id="R-HOLD-SMALL",
                priority=10,
                enabled=True,
                when={"fact": "event.amount", "op": "eq", "value": 5000},
                then=RuleOutcome("HOLD", "ACCOUNT_TAKEOVER", freeze=False),
                stop=True,
            ),
            CompiledRule(
                id="R-FREEZE-BIG",
                priority=20,
                enabled=True,
                when={"fact": "event.amount", "op": "eq", "value": 20000},
                then=RuleOutcome("DECLINE", "ACCOUNT_TAKEOVER", freeze=True),
                stop=True,
            ),
        ),
    )

    async def _run() -> None:
        app = create_app(compiler=StaticTestCompiler(initial=ruleset))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            await client.post(
                "/decide",
                json=make_session_start("S-AV", gap_timeout_ms=80),
            )
            # seq=2: APPROVE transfer to X-APP (amount 1000) -> balance 99000
            r2 = await client.post(
                "/decide",
                json=make_transfer(
                    "S-AV", 2, "2026-12-10T22:01:00+06:00", amount=1000, cp_account_id="X-APP"
                ),
            )
            assert r2.json()["decision"] == "APPROVE"
            assert r2.json()["balance_after"] == 99000

            # seq=3: HOLD transfer to X-HELD (amount 5000, NPSB) -> balance 94000
            r3 = await client.post(
                "/decide",
                json=make_transfer(
                    "S-AV", 3, "2026-12-10T22:02:00+06:00", amount=5000, cp_account_id="X-HELD"
                ),
            )
            assert r3.json()["decision"] == "HOLD"
            assert r3.json()["balance_after"] == 94000

            # seq=4: DECLINE + FREEZE transfer to X-DEC (amount 20000) -> balance stays 94000, account A-1 frozen!
            r4 = await client.post(
                "/decide",
                json=make_transfer(
                    "S-AV", 4, "2026-12-10T22:03:00+06:00", amount=20000, cp_account_id="X-DEC"
                ),
            )
            assert r4.json()["decision"] == "DECLINE"
            assert r4.json()["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]

            # seq=5: FRAUD verdict on APPROVED seq=2 -> no balance change, but X-APP is now confirmed_fraud!
            await client.post(
                "/decide",
                json={
                    "session_id": "S-AV",
                    "seq": 5,
                    "type": "ANALYST_VERDICT",
                    "ts": "2026-12-10T22:04:00+06:00",
                    "received_at": "2026-12-10T22:04:00+06:00",
                    "ref_seq": 2,
                    "verdict": "FRAUD",
                },
            )
            assert app.state.engine.sessions["S-AV"].ledger.balances["A-1"] == 94000
            assert "X-APP" in app.state.engine.sessions["S-AV"].ledger.confirmed_fraud_payees

            # seq=6: FRAUD verdict on DECLINED seq=4 -> no balance change, but X-DEC is now confirmed_fraud!
            await client.post(
                "/decide",
                json={
                    "session_id": "S-AV",
                    "seq": 6,
                    "type": "ANALYST_VERDICT",
                    "ts": "2026-12-10T22:05:00+06:00",
                    "received_at": "2026-12-10T22:05:00+06:00",
                    "ref_seq": 4,
                    "verdict": "FRAUD",
                },
            )
            assert "X-DEC" in app.state.engine.sessions["S-AV"].ledger.confirmed_fraud_payees

            # seq=7: FRAUD verdict on held seq=3 -> releases 5000 back into FROZEN account A-1 (balance -> 99000)!
            await client.post(
                "/decide",
                json={
                    "session_id": "S-AV",
                    "seq": 7,
                    "type": "ANALYST_VERDICT",
                    "ts": "2026-12-10T22:06:00+06:00",
                    "received_at": "2026-12-10T22:06:00+06:00",
                    "ref_seq": 3,
                    "verdict": "FRAUD",
                },
            )
            assert app.state.engine.sessions["S-AV"].ledger.balances["A-1"] == 99000

            # seq=8: Verdict pointing to non-money seq=1 (SESSION_START) & seq=9 pointing to future seq=99 -> safe ACK!
            for seq_num, ref in ((8, 1), (9, 99)):
                r = await client.post(
                    "/decide",
                    json={
                        "session_id": "S-AV",
                        "seq": seq_num,
                        "type": "ANALYST_VERDICT",
                        "ts": f"2026-12-10T22:0{seq_num}:00+06:00",
                        "received_at": f"2026-12-10T22:0{seq_num}:00+06:00",
                        "ref_seq": ref,
                        "verdict": "LEGIT",
                    },
                )
                assert r.status_code == 200
                assert r.json()["decision"] == "ACK"
            assert app.state.engine.sessions["S-AV"].ledger.balances["A-1"] == 99000

            # seq=10: A-2 (unfrozen) transfers to X-DEC -> blocked by R-CONFIRMED!
            r10 = await client.post(
                "/decide",
                json=make_transfer(
                    "S-AV",
                    10,
                    "2026-12-10T22:10:00+06:00",
                    account_id="A-2",
                    customer=make_customer("C-2"),
                    amount=1000,
                    cp_account_id="X-DEC",
                ),
            )
            assert r10.json()["decision"] == "DECLINE"
            assert r10.json()["matched_rules"] == ["R-CONFIRMED"]
            assert r10.json()["facts"]["counterparty.confirmed_fraud"] is True

    asyncio.run(_run())


def test_inflight_and_buffered_duplicates_and_mismatches() -> None:
    """Concurrent duplicates & PAYLOAD_MISMATCH during in-flight SESSION_START and buffered OOO."""

    async def _run() -> None:
        compiler = SlowStartCompiler(delay_s=0.08)
        app = create_app(compiler=compiler)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            start_ev = make_session_start("S-INF", gap_timeout_ms=500)
            start_diff = make_session_start(
                "S-INF", gap_timeout_ms=500, hold_capacity_per_hour=99
            )

            async def send(delay: float, ev: dict) -> httpx.Response:
                if delay:
                    await asyncio.sleep(delay)
                return await client.post("/decide", json=ev)

            # Fire SESSION_START, an identical duplicate while in-flight, and a mismatched one while in-flight!
            r1, r1_dup, r1_bad = await asyncio.gather(
                send(0.0, start_ev),
                send(0.02, start_ev),
                send(0.03, start_diff),
            )
            assert r1.status_code == 200
            assert r1_dup.status_code == 200
            assert r1_dup.json() == r1.json()
            assert r1_bad.status_code == 409
            assert r1_bad.json() == {"error": "PAYLOAD_MISMATCH"}
            assert compiler.start_calls == 1

            # Buffer seq=3 (waiting for seq=2); send mismatched seq=3 -> must immediately return 409!
            ev2 = make_transfer("S-INF", 2, "2026-12-10T22:01:00+06:00", amount=1000)
            ev3 = make_transfer("S-INF", 3, "2026-12-10T22:02:00+06:00", amount=2000)
            ev3_bad = make_transfer("S-INF", 3, "2026-12-10T22:02:00+06:00", amount=9999)

            r3, r3_bad, r2 = await asyncio.gather(
                send(0.0, ev3),
                send(0.02, ev3_bad),
                send(0.05, ev2),
            )
            assert r3_bad.status_code == 409
            assert r3_bad.json() == {"error": "PAYLOAD_MISMATCH"}
            assert r2.status_code == 200
            assert r3.status_code == 200
            assert r3.json()["balance_after"] == 97000

    asyncio.run(_run())


def test_zero_hold_capacity_64bit_ints_self_transfer_dhaka_midnight_and_empty_memo() -> None:
    """Verify hold_capacity=0, >32-bit ints, INTERNAL self-transfer, Dhaka midnight rollover, and empty memo ''."""
    hold_rule = CompiledRule(
        id="R-HOLD-0",
        priority=10,
        enabled=True,
        when={"fact": "event.amount", "op": "gte", "value": 5_000_000_000},
        then=RuleOutcome("HOLD", "ACCOUNT_TAKEOVER", freeze=False),
        stop=True,
    )
    ruleset = CompiledRuleset(
        version="R-BIG",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=(hold_rule,),
    )

    async def _run() -> None:
        app = create_app(compiler=StaticTestCompiler(initial=ruleset))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            await client.post(
                "/decide",
                json=make_session_start(
                    "S-BIG",
                    hold_capacity_per_hour=0,
                    accounts=[
                        {
                            "account_id": "A-1",
                            "customer_id": "C-1",
                            "balance": 10_000_000_000,
                        }
                    ],
                ),
            )
            # 64-bit INTERNAL self-transfer with hold_capacity_per_hour=0 -> HOLD overridden to APPROVE, net balance unchanged!
            r2 = await client.post(
                "/decide",
                json=make_transfer(
                    "S-BIG",
                    2,
                    "2026-12-11T00:30:00+06:00",
                    account_id="A-1",
                    rail="INTERNAL",
                    cp_account_id="A-1",
                    amount=5_000_000_000,
                    first_seen="2026-12-10",
                    memo="",
                ),
            )
            b2 = r2.json()
            assert b2["decision"] == "APPROVE"
            assert b2["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
            assert b2["matched_rules"] == ["R-HOLD-0"]
            assert b2["balance_after"] == 10_000_000_000

    asyncio.run(_run())

    # Dhaka midnight rollover (2026-12-11T00:30:00+06:00 is 2026-12-10T18:30:00Z in UTC!)
    ev = make_transfer(
        "S-BIG",
        2,
        "2026-12-11T00:30:00+06:00",
        amount=5_000_000_000,
        customer=make_customer("C-1", avg_monthly_out=1_000_000_000),
        first_seen="2026-12-10",
        memo="",
    )
    ts = datetime.fromisoformat(ev["ts"]).astimezone(DHAKA_TZ)
    hist = HistoryStore()
    assert compute_builtin_fact("txn.hour", ev, ts, 10_000_000_000, hist, set()) == 0
    assert compute_builtin_fact("counterparty.first_seen_days", ev, ts, 10_000_000_000, hist, set()) == 1
    assert compute_builtin_fact("txn.amount_pct_of_monthly_avg", ev, ts, 10_000_000_000, hist, set()) == 500

    # Empty string "" is PRESENT (not missing!)
    assert evaluate_condition({"fact": "event.memo", "op": "is_missing", "value": None}, ev, {}) is False
    assert evaluate_condition({"fact": "event.memo", "op": "eq", "value": ""}, ev, {}) is True
    hist.append(HistoryEvent(2, "TRANSFER", ts, ev, "APPROVE"))
    ev3 = make_transfer("S-BIG", 3, "2026-12-11T00:35:00+06:00", amount=100)
    assert compute_feature("f.last_memo", ev3, datetime.fromisoformat(ev3["ts"]).astimezone(DHAKA_TZ), hist) == ""


def test_remaining_event_types_validation() -> None:
    """Validate error handling on CARD_TXN, ANALYST_VERDICT, SESSION_START, RULES_UPDATE, LOGIN."""

    async def _run() -> None:
        app = create_app()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # SESSION_START with seq != 1 -> INVALID_FIELD
            bad_start = make_session_start("S-V2")
            bad_start["seq"] = 2
            assert (await client.post("/decide", json=bad_start)).json() == {
                "error": "INVALID_FIELD"
            }

            # SESSION_START with negative balance -> INVALID_FIELD
            bad_bal = make_session_start(
                "S-V2",
                accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": -1}],
            )
            assert (await client.post("/decide", json=bad_bal)).json() == {
                "error": "INVALID_FIELD"
            }

            # Start valid session
            assert (await client.post("/decide", json=make_session_start("S-V2"))).status_code == 200

            # CARD_TXN with bad entry_mode -> INVALID_FIELD
            bad_card = {
                "session_id": "S-V2",
                "seq": 2,
                "type": "CARD_TXN",
                "ts": "2026-12-10T22:05:00+06:00",
                "received_at": "2026-12-10T22:05:00+06:00",
                "customer": make_customer("C-1"),
                "account_id": "A-1",
                "amount": 100,
                "card_id": "CARD-1",
                "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"},
                "entry_mode": "SWIPE",
            }
            assert (await client.post("/decide", json=bad_card)).json() == {
                "error": "INVALID_FIELD"
            }

            # ANALYST_VERDICT with bad verdict -> INVALID_FIELD
            bad_verdict = {
                "session_id": "S-V2",
                "seq": 2,
                "type": "ANALYST_VERDICT",
                "ts": "2026-12-10T22:05:00+06:00",
                "received_at": "2026-12-10T22:05:00+06:00",
                "ref_seq": 1,
                "verdict": "MAYBE",
            }
            assert (await client.post("/decide", json=bad_verdict)).json() == {
                "error": "INVALID_FIELD"
            }

            # LOGIN with non-bool success -> INVALID_FIELD
            bad_login = {
                "session_id": "S-V2",
                "seq": 2,
                "type": "LOGIN",
                "ts": "2026-12-10T22:05:00+06:00",
                "received_at": "2026-12-10T22:05:00+06:00",
                "customer": make_customer("C-1"),
                "device_id": "D-1",
                "geo": "Dhaka",
                "success": "true",
            }
            assert (await client.post("/decide", json=bad_login)).json() == {
                "error": "INVALID_FIELD"
            }

            # RULES_UPDATE with null rules -> MISSING_FIELD
            bad_upd = {
                "session_id": "S-V2",
                "seq": 2,
                "type": "RULES_UPDATE",
                "ts": "2026-12-10T22:05:00+06:00",
                "received_at": "2026-12-10T22:05:00+06:00",
                "rules": None,
            }
            assert (await client.post("/decide", json=bad_upd)).json() == {
                "error": "MISSING_FIELD"
            }

            # received_at earlier than ts -> INVALID_FIELD
            bad_ra = make_transfer("S-V2", 2, "2026-12-10T22:05:00+06:00")
            bad_ra["received_at"] = "2026-12-10T22:04:59+06:00"
            r_ra = await client.post("/decide", json=bad_ra)
            assert r_ra.status_code == 400
            assert r_ra.json() == {"error": "INVALID_FIELD"}

            # customer.id != owner of account_id -> INVALID_FIELD
            bad_owner = make_transfer(
                "S-V2", 2, "2026-12-10T22:05:00+06:00", account_id="A-2"
            )
            r_own = await client.post("/decide", json=bad_owner)
            assert r_own.status_code == 400
            assert r_own.json() == {"error": "INVALID_FIELD"}

    asyncio.run(_run())


def test_duplicate_with_changed_received_at_and_cancelled_timeout_no_debit() -> None:
    """Retries with later received_at return original response; cancelled waiting events never debit."""
    import time
    from unittest.mock import patch

    async def _run() -> None:
        app = create_app()
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://testserver"
            ) as client:
                await client.post(
                    "/decide", json=make_session_start("S-DUP-RA", gap_timeout_ms=100)
                )
                ev2 = make_transfer("S-DUP-RA", 2, "2026-12-10T22:01:00+06:00", amount=5000)
                r2 = await client.post("/decide", json=ev2)
                assert r2.status_code == 200

                # Retry cached seq=2 with a later received_at -> identical 200 response
                ev2_later = {**ev2, "received_at": "2026-12-10T22:05:00+06:00"}
                r2_dup = await client.post("/decide", json=ev2_later)
                assert r2_dup.status_code == 200
                assert r2_dup.json() == r2.json()

                # Retry buffered seq=4 with a later received_at -> identical 200 response
                ev4 = make_transfer("S-DUP-RA", 4, "2026-12-10T22:03:00+06:00", amount=3000)
                ev4_later = {**ev4, "received_at": "2026-12-10T22:06:00+06:00"}
                t4a = asyncio.create_task(client.post("/decide", json=ev4))
                await asyncio.sleep(0.015)
                t4b = asyncio.create_task(client.post("/decide", json=ev4_later))
                ev3 = make_transfer("S-DUP-RA", 3, "2026-12-10T22:02:00+06:00", amount=2000)
                await client.post("/decide", json=ev3)
                r4a, r4b = await asyncio.gather(t4a, t4b)
                assert r4a.status_code == 200
                assert r4b.status_code == 200
                assert r4a.json() == r4b.json()

                # Six simultaneous gaps finish within 1x gap_timeout_ms (no stacking!)
                await client.post(
                    "/decide", json=make_session_start("S-6G", gap_timeout_ms=120)
                )
                t0 = time.monotonic()
                resps = await asyncio.gather(
                    *(
                        client.post(
                            "/decide",
                            json=make_transfer(
                                "S-6G", n, f"2026-12-10T22:00:{n:02d}+06:00", amount=10
                            ),
                        )
                        for n in (3, 5, 7, 9, 11, 13)
                    )
                )
                elapsed = time.monotonic() - t0
                assert all(r.status_code == 200 for r in resps)
                assert elapsed < 0.45, f"Six simultaneous gaps stacked to {elapsed:.2f}s"

                # Cancelled waiting request must NOT debit after disconnect
                await client.post(
                    "/decide", json=make_session_start("S-CANC", gap_timeout_ms=150)
                )
                ev_wait = make_transfer("S-CANC", 3, "2026-12-10T22:02:00+06:00", amount=1000)
                waiter = asyncio.create_task(client.post("/decide", json=ev_wait))
                await asyncio.sleep(0.02)
                waiter.cancel()
                try:
                    await waiter
                except asyncio.CancelledError:
                    pass
                await asyncio.sleep(0.2)
                assert app.state.engine.sessions["S-CANC"].ledger.balances["A-1"] == 100000

                # History write failure never leaves a partial debit behind for retry
                await client.post("/decide", json=make_session_start("S-ATOMIC"))
                ledger = app.state.engine.sessions["S-ATOMIC"].ledger
                ev_atom = make_transfer("S-ATOMIC", 2, "2026-12-10T22:01:00+06:00", amount=1000)
                with patch.object(ledger.history, "append", side_effect=RuntimeError("fault")):
                    r_fail = await client.post("/decide", json=ev_atom)
                assert r_fail.status_code == 500
                r_retry = await client.post("/decide", json=ev_atom)
                assert r_retry.status_code == 200
                assert r_retry.json()["balance_after"] == 99000
        finally:
            app.state.engine.close()

    asyncio.run(_run())
