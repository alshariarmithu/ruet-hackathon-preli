"""Tests verifying Night 0 initial-ruleset fixture and hardcoded R-1 behaviour."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx

from night_watch.app import create_app
from night_watch.models import CompiledRule, CompiledRuleset, RuleOutcome
from night_watch.rule_compiler import build_night_0_initial_ruleset
from scripts.replay_night import compare_delivery, replay_fixture
from tests.helpers import StaticTestCompiler, make_customer, make_session_start, make_transfer

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "night_0_initial_ruleset.json"
OFFICIAL_NIGHT_0_PATH = (
    Path(__file__).resolve().parents[1] / "problem_set" / "Night_Watch_Night_0.json"
)
_R_ATO_02_RULE = {
    "id": "R-ATO-02",
    "priority": 10,
    "enabled": True,
    "text": (
        "If the customer's SIM was swapped 60 minutes ago or less, and it's a transfer "
        "to a payee they have never paid before, and on top of both of those either the "
        "amount is 50000 Taka or more or the account has already sent 1 or more outgoing "
        "payments (transfers, MFS cash-outs, card payments or bill payments) in the 10 "
        "minutes before this one, then decline it as an account takeover, freeze the "
        "account, and don't check any further rules."
    ),
}


def test_night_0_initial_ruleset_fixture_exact_replay() -> None:
    """Replay tests/fixtures/night_0_initial_ruleset.json including OOO wave [4, 3]."""
    errors = asyncio.run(replay_fixture(FIXTURE_PATH, base_url=None, ooo_stagger_ms=30))
    assert errors == [], "\n".join(errors)


def test_r1_triggers_decline_and_freeze_on_high_amount_after_sim_swap() -> None:
    """Verify R-ATO-02 triggers DECLINE + FREEZE when amount >= 50000 after SIM swap."""

    async def _run() -> None:
        app = create_app()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            start_ev = make_session_start(
                "S-R1-A",
                accounts=[
                    {"account_id": "A-113", "customer_id": "C-113", "balance": 80000}
                ],
            )
            start_ev["config"]["rules"]["rules"] = [_R_ATO_02_RULE]
            r1 = await client.post("/decide", json=start_ev)
            assert r1.status_code == 200
            assert r1.json()["decision"] == "ACK"

            cust = make_customer("C-113", home_geo="Rajshahi")
            r2 = await client.post(
                "/decide",
                json={
                    "session_id": "S-R1-A",
                    "seq": 2,
                    "type": "SIM_SWAP",
                    "ts": "2026-12-10T23:05:00+06:00",
                    "received_at": "2026-12-10T23:05:01+06:00",
                    "customer": cust,
                },
            )
            assert r2.status_code == 200

            # Live RULES_UPDATE rephrasing R-ATO-02 in R-2 wording keeps R-ATO-02 active.
            r3 = await client.post(
                "/decide",
                json={
                    "session_id": "S-R1-A",
                    "seq": 3,
                    "type": "RULES_UPDATE",
                    "ts": "2026-12-10T23:10:00+06:00",
                    "received_at": "2026-12-10T23:10:00+06:00",
                    "rules": {
                        "version": "R-2",
                        "default": {"decision": "APPROVE", "reason": "NONE"},
                        "rules": [
                            {
                                "id": "R-ATO-02",
                                "priority": 10,
                                "enabled": True,
                                "text": (
                                    "Decline it as an account takeover and freeze the account when three things come together: "
                                    "the customer's latest SIM swap was 60 minutes ago or less, it's a transfer to a payee this "
                                    "customer has never paid before, and either the amount is at least 50000 Taka or this account "
                                    "already made at least 1 outgoing payment (a transfer, MFS cash-out, card payment or bill payment) "
                                    "in the 10 minutes before this one. Once that matches, don't check any further rules."
                                ),
                            }
                        ],
                    },
                },
            )
            assert r3.status_code == 200
            assert r3.json() == {
                "decision": "ACK",
                "reason_codes": ["NONE"],
                "matched_rules": [],
                "actions": [],
            }

            # Transfer 50000 to new payee 15m after SIM swap -> triggers R-ATO-02!
            r4 = await client.post(
                "/decide",
                json=make_transfer(
                    "S-R1-A",
                    4,
                    "2026-12-10T23:20:00+06:00",
                    account_id="A-113",
                    customer=cust,
                    amount=50000,
                    first_seen=None,
                ),
            )
            assert r4.status_code == 200
            b4 = r4.json()
            assert b4["decision"] == "DECLINE"
            assert b4["reason_codes"] == ["ACCOUNT_TAKEOVER"]
            assert b4["matched_rules"] == ["R-ATO-02"]
            assert b4["actions"] == [{"type": "FREEZE", "account_id": "A-113"}]
            assert b4["balance_after"] == 80000
            assert b4["facts"] == {
                "f.mins_since_sim_swap": 15,
                "counterparty.is_new": True,
                "f.out_count_10m": 0,
            }

            # Subsequent money-out is declined at Step 2 (ACCOUNT_FROZEN), no facts.
            r5 = await client.post(
                "/decide",
                json=make_transfer(
                    "S-R1-A",
                    5,
                    "2026-12-10T23:25:00+06:00",
                    account_id="A-113",
                    customer=cust,
                    amount=1000,
                    first_seen="2025-01-01",
                ),
            )
            b5 = r5.json()
            assert b5["decision"] == "DECLINE"
            assert b5["reason_codes"] == ["ACCOUNT_FROZEN"]
            assert b5["matched_rules"] == []
            assert b5["actions"] == []
            assert b5["balance_after"] == 80000
            assert "facts" not in b5

            # Money-in still credits even into a frozen account!
            r6 = await client.post(
                "/decide",
                json={
                    "session_id": "S-R1-A",
                    "seq": 6,
                    "type": "SALARY_CREDIT",
                    "ts": "2026-12-10T23:26:00+06:00",
                    "received_at": "2026-12-10T23:26:00+06:00",
                    "customer": cust,
                    "account_id": "A-113",
                    "amount": 20000,
                    "source": "ACME Corp",
                },
            )
            b6 = r6.json()
            assert b6["decision"] == "APPROVE"
            assert b6["reason_codes"] == ["NONE"]
            assert b6["balance_after"] == 100000

    asyncio.run(_run())


def test_r1_triggers_on_second_branch_out_count_10m() -> None:
    """Verify R-ATO-02 triggers when f.out_count_10m >= 1 even if amount < 50000."""

    async def _run() -> None:
        app = create_app()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            start_b = make_session_start(
                "S-R1-B",
                accounts=[
                    {"account_id": "A-113", "customer_id": "C-113", "balance": 80000}
                ],
            )
            start_b["config"]["rules"]["rules"] = [_R_ATO_02_RULE]
            await client.post("/decide", json=start_b)
            cust = make_customer("C-113")
            await client.post(
                "/decide",
                json={
                    "session_id": "S-R1-B",
                    "seq": 2,
                    "type": "SIM_SWAP",
                    "ts": "2026-12-10T23:05:00+06:00",
                    "received_at": "2026-12-10T23:05:00+06:00",
                    "customer": cust,
                },
            )
            # First small transfer at 23:15 -> APPROVE (f.out_count_10m = 0, amount = 5000)
            r3 = await client.post(
                "/decide",
                json=make_transfer(
                    "S-R1-B",
                    3,
                    "2026-12-10T23:15:00+06:00",
                    account_id="A-113",
                    customer=cust,
                    amount=5000,
                    first_seen=None,
                ),
            )
            assert r3.json()["decision"] == "APPROVE"
            assert r3.json()["balance_after"] == 75000

            # Second small transfer at 23:25 (exactly 10m later, inclusive window!) -> DECLINE + FREEZE
            r4 = await client.post(
                "/decide",
                json=make_transfer(
                    "S-R1-B",
                    4,
                    "2026-12-10T23:25:00+06:00",
                    account_id="A-113",
                    customer=cust,
                    amount=5000,
                    first_seen=None,
                ),
            )
            b4 = r4.json()
            assert b4["decision"] == "DECLINE"
            assert b4["reason_codes"] == ["ACCOUNT_TAKEOVER"]
            assert b4["matched_rules"] == ["R-ATO-02"]
            assert b4["actions"] == [{"type": "FREEZE", "account_id": "A-113"}]
            assert b4["balance_after"] == 75000
            assert b4["facts"] == {
                "f.mins_since_sim_swap": 20,
                "counterparty.is_new": True,
                "f.out_count_10m": 1,
            }

    asyncio.run(_run())


def test_official_night_0_exact_match_when_r2_supplied_via_compiler_hook() -> None:
    """Proves core engine matches problem_set/Night_Watch_Night_0.json 100% once a compiler supplies R-2."""
    import json

    r1 = build_night_0_initial_ruleset()
    r2 = CompiledRuleset(
        version="R-2",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=(
            r1.rules[0],
            CompiledRule(
                id="R-ATO-03",
                priority=20,
                enabled=True,
                when={
                    "all": [
                        {"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
                        {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
                    ]
                },
                then=RuleOutcome(
                    decision="HOLD", reason="ACCOUNT_TAKEOVER", freeze=False
                ),
                stop=False,
            ),
        ),
    )

    async def _run() -> None:
        data = json.loads(OFFICIAL_NIGHT_0_PATH.read_text(encoding="utf-8"))
        app = create_app(compiler=StaticTestCompiler(initial=r1, updates=[r2]))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            deliveries = data["deliveries"]
            # seq 1, 2
            for idx in (0, 1):
                resp = await client.post("/decide", json=deliveries[idx]["event"])
                assert (
                    compare_delivery(
                        idx,
                        deliveries[idx]["status"],
                        deliveries[idx]["body"],
                        resp.status_code,
                        resp.json(),
                    )
                    == []
                )

            # OOO wave [4, 3]: deliveries[3] (seq 4) before deliveries[2] (seq 3)
            async def send(delay: float, idx: int) -> tuple[int, httpx.Response]:
                if delay:
                    await asyncio.sleep(delay)
                return idx, await client.post("/decide", json=deliveries[idx]["event"])

            res_4, res_3 = await asyncio.gather(send(0.0, 3), send(0.03, 2))
            for idx, resp in (res_4, res_3):
                assert (
                    compare_delivery(
                        idx,
                        deliveries[idx]["status"],
                        deliveries[idx]["body"],
                        resp.status_code,
                        resp.json(),
                    )
                    == []
                )

            # seq 5 (RULES_UPDATE), seq 6 (TRANSFER), seq 7 (SESSION_END)
            for idx in (4, 5, 6):
                resp = await client.post("/decide", json=deliveries[idx]["event"])
                assert (
                    compare_delivery(
                        idx,
                        deliveries[idx]["status"],
                        deliveries[idx]["body"],
                        resp.status_code,
                        resp.json(),
                    )
                    == []
                )

    asyncio.run(_run())

