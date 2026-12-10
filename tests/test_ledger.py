"""Tests for Bank Mechanics: HOLD capacity, INTERNAL transfers, ANALYST_VERDICT, and 422."""

from __future__ import annotations

import asyncio

import httpx

from night_watch.app import create_app
from night_watch.models import CompiledRule, CompiledRuleset, RuleOutcome
from night_watch.rule_compiler import CompilationError
from tests.helpers import StaticTestCompiler, make_customer, make_session_start, make_transfer


def test_hold_capacity_internal_transfer_and_analyst_verdicts() -> None:
    """Verify HOLD reservation, hourly capacity overflow, INTERNAL credit timing, and FRAUD payee flag."""
    hold_all_rule = CompiledRule(
        id="R-HOLD",
        priority=10,
        enabled=True,
        when={"fact": "event.amount", "op": "gte", "value": 1000},
        then=RuleOutcome("HOLD", "SOCIAL_ENGINEERING_SCAM", freeze=False),
        stop=False,
    )
    fraud_payee_rule = CompiledRule(
        id="R-FRAUD-CP",
        priority=5,
        enabled=True,
        when={"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True},
        then=RuleOutcome("DECLINE", "MULE_ACTIVITY", freeze=False),
        stop=True,
    )
    ruleset = CompiledRuleset(
        version="R-LEDGER",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=(hold_all_rule, fraud_payee_rule),
    )

    async def _run() -> None:
        app = create_app(compiler=StaticTestCompiler(initial=ruleset))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # hold_capacity_per_hour = 2
            await client.post(
                "/decide",
                json=make_session_start(
                    "S-L",
                    hold_capacity_per_hour=2,
                    accounts=[
                        {"account_id": "A-1", "customer_id": "C-1", "balance": 100000},
                        {"account_id": "A-2", "customer_id": "C-2", "balance": 10000},
                    ],
                ),
            )

            # seq=2 (23:10): INTERNAL transfer A-1 -> A-2 (10000) -> HOLD #1 (reserves A-1, A-2 NOT credited yet)
            r2 = await client.post(
                "/decide",
                json=make_transfer(
                    "S-L",
                    2,
                    "2026-12-10T23:10:00+06:00",
                    account_id="A-1",
                    rail="INTERNAL",
                    cp_account_id="A-2",
                    amount=10000,
                ),
            )
            assert r2.json()["decision"] == "HOLD"
            assert r2.json()["balance_after"] == 90000
            assert app.state.engine.sessions["S-L"].ledger.balances["A-2"] == 10000

            # seq=3 (23:20): NPSB transfer A-1 -> X-SCAM (15000) -> HOLD #2 (hour 23 capacity now 2/2)
            r3 = await client.post(
                "/decide",
                json=make_transfer(
                    "S-L",
                    3,
                    "2026-12-10T23:20:00+06:00",
                    account_id="A-1",
                    cp_account_id="X-SCAM",
                    amount=15000,
                ),
            )
            assert r3.json()["decision"] == "HOLD"
            assert r3.json()["balance_after"] == 75000

            # seq=4 (23:25): ANALYST_VERDICT FRAUD on seq=3 -> releases 15000 back to A-1, marks X-SCAM confirmed_fraud!
            # Capacity for hour 23 does NOT come back!
            r4 = await client.post(
                "/decide",
                json={
                    "session_id": "S-L",
                    "seq": 4,
                    "type": "ANALYST_VERDICT",
                    "ts": "2026-12-10T23:25:00+06:00",
                    "received_at": "2026-12-10T23:25:00+06:00",
                    "ref_seq": 3,
                    "verdict": "FRAUD",
                },
            )
            assert r4.json()["decision"] == "ACK"
            assert app.state.engine.sessions["S-L"].ledger.balances["A-1"] == 90000

            # seq=5 (23:30): Another transfer in hour 23 -> HOLD_CAPACITY_EXCEEDED -> APPROVE, matched_rules kept!
            # Since it's INTERNAL and approved, A-2 IS credited immediately!
            r5 = await client.post(
                "/decide",
                json=make_transfer(
                    "S-L",
                    5,
                    "2026-12-10T23:30:00+06:00",
                    account_id="A-1",
                    rail="INTERNAL",
                    cp_account_id="A-2",
                    amount=5000,
                ),
            )
            b5 = r5.json()
            assert b5["decision"] == "APPROVE"
            assert b5["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
            assert b5["matched_rules"] == ["R-HOLD"]
            assert b5["balance_after"] == 85000
            assert app.state.engine.sessions["S-L"].ledger.balances["A-2"] == 15000

            # seq=6 (23:35): ANALYST_VERDICT LEGIT on held INTERNAL transfer seq=2 -> A-2 gets 10000 now!
            r6 = await client.post(
                "/decide",
                json={
                    "session_id": "S-L",
                    "seq": 6,
                    "type": "ANALYST_VERDICT",
                    "ts": "2026-12-10T23:35:00+06:00",
                    "received_at": "2026-12-10T23:35:00+06:00",
                    "ref_seq": 2,
                    "verdict": "LEGIT",
                },
            )
            assert r6.json()["decision"] == "ACK"
            assert app.state.engine.sessions["S-L"].ledger.balances["A-1"] == 85000
            assert app.state.engine.sessions["S-L"].ledger.balances["A-2"] == 25000

            # seq=7 (23:36): Repeated verdict on already-resolved seq=2 -> no double credit!
            await client.post(
                "/decide",
                json={
                    "session_id": "S-L",
                    "seq": 7,
                    "type": "ANALYST_VERDICT",
                    "ts": "2026-12-10T23:36:00+06:00",
                    "received_at": "2026-12-10T23:36:00+06:00",
                    "ref_seq": 2,
                    "verdict": "LEGIT",
                },
            )
            assert app.state.engine.sessions["S-L"].ledger.balances["A-2"] == 25000

            # seq=8 (23:40): Transfer to X-SCAM -> counterparty.confirmed_fraud == True -> DECLINE!
            r8 = await client.post(
                "/decide",
                json=make_transfer(
                    "S-L",
                    8,
                    "2026-12-10T23:40:00+06:00",
                    account_id="A-1",
                    cp_account_id="X-SCAM",
                    amount=2000,
                ),
            )
            b8 = r8.json()
            assert b8["decision"] == "DECLINE"
            assert b8["reason_codes"] == ["MULE_ACTIVITY"]
            assert b8["matched_rules"] == ["R-FRAUD-CP"]
            assert b8["facts"]["counterparty.confirmed_fraud"] is True
            assert b8["balance_after"] == 85000

            # seq=9 (00:05 next Dhaka hour!): Fresh hold capacity -> HOLD succeeds!
            r9 = await client.post(
                "/decide",
                json=make_transfer(
                    "S-L",
                    9,
                    "2026-12-11T00:05:00+06:00",
                    account_id="A-1",
                    cp_account_id="X-NEW",
                    amount=2000,
                ),
            )
            assert r9.json()["decision"] == "HOLD"
            assert r9.json()["balance_after"] == 83000

    asyncio.run(_run())


def test_compilation_failed_422_semantics() -> None:
    """Verify Rule Language §1.8: 422 consumes seq, duplicates repeat 422, fallback/previous rules stay active."""

    async def _run() -> None:
        # Case A: SESSION_START fails 422 -> night exists with default ruleset only.
        app_a = create_app(compiler=StaticTestCompiler(initial=CompilationError("boom")))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_a), base_url="http://testserver"
        ) as client:
            start_ev = make_session_start(
                "S-422-A", default_decision="APPROVE", default_reason="NONE"
            )
            r1 = await client.post("/decide", json=start_ev)
            assert r1.status_code == 422
            assert r1.json() == {"error": "COMPILATION_FAILED"}

            # Duplicate SESSION_START gets the exact same 422.
            r1_dup = await client.post("/decide", json=start_ev)
            assert r1_dup.status_code == 422
            assert r1_dup.json() == {"error": "COMPILATION_FAILED"}

            # Night continues using default ruleset!
            r2 = await client.post(
                "/decide",
                json=make_transfer(
                    "S-422-A", 2, "2026-12-10T22:10:00+06:00", amount=5000
                ),
            )
            assert r2.status_code == 200
            assert r2.json()["decision"] == "APPROVE"
            assert r2.json()["balance_after"] == 95000

        # Case B: RULES_UPDATE fails 422 -> previous ruleset stays in force.
        initial_rs = CompiledRuleset(
            version="R-1",
            default_decision="APPROVE",
            default_reason="NONE",
            rules=(
                CompiledRule(
                    id="R-KEEP",
                    priority=10,
                    enabled=True,
                    when={"fact": "event.amount", "op": "gte", "value": 1000},
                    then=RuleOutcome("HOLD", "ACCOUNT_TAKEOVER"),
                    stop=True,
                ),
            ),
        )
        app_b = create_app(
            compiler=StaticTestCompiler(
                initial=initial_rs, updates=[CompilationError("bad update")]
            )
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_b), base_url="http://testserver"
        ) as client:
            assert (
                await client.post("/decide", json=make_session_start("S-422-B"))
            ).status_code == 200

            upd = {
                "session_id": "S-422-B",
                "seq": 2,
                "type": "RULES_UPDATE",
                "ts": "2026-12-10T22:05:00+06:00",
                "received_at": "2026-12-10T22:05:00+06:00",
                "rules": {
                    "version": "R-2",
                    "default": {"decision": "APPROVE", "reason": "NONE"},
                    "rules": [],
                },
            }
            r2 = await client.post("/decide", json=upd)
            assert r2.status_code == 422
            assert r2.json() == {"error": "COMPILATION_FAILED"}
            assert (await client.post("/decide", json=upd)).status_code == 422

            # Previous R-KEEP rule is STILL active!
            r3 = await client.post(
                "/decide",
                json=make_transfer(
                    "S-422-B", 3, "2026-12-10T22:10:00+06:00", amount=2000
                ),
            )
            assert r3.status_code == 200
            assert r3.json()["decision"] == "HOLD"
            assert r3.json()["matched_rules"] == ["R-KEEP"]

    asyncio.run(_run())
