"""Tests for OOO sequencing, gap timeout, STALE_SEQ, idempotency, concurrency & isolation."""

from __future__ import annotations

import asyncio

import httpx

from night_watch.app import create_app
from tests.helpers import make_customer, make_session_start, make_transfer


def test_ooo_reordering_duplicates_and_payload_mismatch() -> None:
    async def _run() -> None:
        app = create_app()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            await client.post(
                "/decide", json=make_session_start("S-OOO", gap_timeout_ms=300)
            )

            ev2 = make_transfer("S-OOO", 2, "2026-12-10T22:01:00+06:00", amount=10000)
            ev3 = make_transfer("S-OOO", 3, "2026-12-10T22:02:00+06:00", amount=20000)
            ev4 = make_transfer("S-OOO", 4, "2026-12-10T22:03:00+06:00", amount=30000)

            # Send 4, then 3, then duplicate 4 (while buffered!), then 2.
            async def send(delay: float, ev: dict) -> httpx.Response:
                if delay:
                    await asyncio.sleep(delay)
                return await client.post("/decide", json=ev)

            r4, r3, r4_dup, r2 = await asyncio.gather(
                send(0.0, ev4),
                send(0.02, ev3),
                send(0.03, ev4),
                send(0.05, ev2),
            )
            assert r2.json()["balance_after"] == 90000
            assert r3.json()["balance_after"] == 70000
            assert r4.json()["balance_after"] == 40000
            assert r4_dup.status_code == 200
            assert r4_dup.json() == r4.json()

            # Replay seq=2 later -> must return original balance_after=90000!
            r2_replay = await client.post("/decide", json=ev2)
            assert r2_replay.status_code == 200
            assert r2_replay.json() == r2.json()

            # PAYLOAD_MISMATCH on seq=2 with different amount
            ev2_bad = dict(ev2, amount=9999)
            r2_mismatch = await client.post("/decide", json=ev2_bad)
            assert r2_mismatch.status_code == 409
            assert r2_mismatch.json() == {"error": "PAYLOAD_MISMATCH"}

            # PAYLOAD_MISMATCH on LOGIN: 1 vs true distinction in extra field
            login5 = {
                "session_id": "S-OOO",
                "seq": 5,
                "type": "LOGIN",
                "ts": "2026-12-10T22:04:00+06:00",
                "received_at": "2026-12-10T22:04:00+06:00",
                "customer": make_customer("C-1"),
                "device_id": "D-1",
                "geo": "Dhaka",
                "success": True,
                "meta_flag": 1,
            }
            assert (await client.post("/decide", json=login5)).status_code == 200
            login5_diff = dict(login5, meta_flag=True)
            r5_mismatch = await client.post("/decide", json=login5_diff)
            assert r5_mismatch.status_code == 409
            assert r5_mismatch.json() == {"error": "PAYLOAD_MISMATCH"}

    asyncio.run(_run())


def test_gap_timeout_and_stale_seq() -> None:
    async def _run() -> None:
        app = create_app()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            await client.post(
                "/decide", json=make_session_start("S-GAP", gap_timeout_ms=120)
            )
            # Drop seq=2 and seq=3; send seq=4 directly.
            ev4 = make_transfer("S-GAP", 4, "2026-12-10T22:05:00+06:00", amount=5000)
            r4 = await client.post("/decide", json=ev4)
            assert r4.status_code == 200
            assert r4.json()["balance_after"] == 95000

            # Late arrivals for dropped seq=2 and seq=3 -> 409 STALE_SEQ.
            ev2 = make_transfer("S-GAP", 2, "2026-12-10T22:01:00+06:00", amount=1000)
            ev3 = make_transfer("S-GAP", 3, "2026-12-10T22:02:00+06:00", amount=1000)
            for ev in (ev2, ev3):
                r = await client.post("/decide", json=ev)
                assert r.status_code == 409
                assert r.json() == {"error": "STALE_SEQ"}

    asyncio.run(_run())


def test_concurrent_30_request_rush_hour_no_overdraft() -> None:
    """30 concurrent transfers of 10000 each against 100000 balance -> exactly 10 APPROVE, 20 INSUFFICIENT_FUNDS."""

    async def _run() -> None:
        app = create_app()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            await client.post(
                "/decide",
                json=make_session_start(
                    "S-RUSH",
                    accounts=[
                        {"account_id": "A-1", "customer_id": "C-1", "balance": 100000}
                    ],
                    gap_timeout_ms=500,
                ),
            )

            # Build 30 transfers seq=2..31 and scramble their send order.
            events = [
                make_transfer(
                    "S-RUSH",
                    seq,
                    f"2026-12-10T22:00:{seq:02d}+06:00",
                    amount=10000,
                )
                for seq in range(2, 32)
            ]
            scrambled = events[::-1]

            responses = await asyncio.gather(
                *(client.post("/decide", json=ev) for ev in scrambled)
            )
            by_seq = {ev["seq"]: r.json() for ev, r in zip(scrambled, responses)}

            for seq in range(2, 12):
                assert by_seq[seq]["decision"] == "APPROVE"
                assert by_seq[seq]["balance_after"] == 100000 - (seq - 1) * 10000
            for seq in range(12, 32):
                assert by_seq[seq]["decision"] == "DECLINE"
                assert by_seq[seq]["reason_codes"] == ["INSUFFICIENT_FUNDS"]
                assert by_seq[seq]["balance_after"] == 0

    asyncio.run(_run())


def test_multi_session_isolation() -> None:
    """Overlapping sessions using identical account IDs must be completely isolated."""

    async def _run() -> None:
        app = create_app()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:

            async def run_night(idx: int) -> None:
                sid = f"S-ISO-{idx}"
                opening = (idx + 1) * 10000
                await client.post(
                    "/decide",
                    json=make_session_start(
                        sid,
                        accounts=[
                            {
                                "account_id": "A-SHARED-NAME",
                                "customer_id": "C-1",
                                "balance": opening,
                            }
                        ],
                    ),
                )
                r = await client.post(
                    "/decide",
                    json=make_transfer(
                        sid,
                        2,
                        "2026-12-10T22:10:00+06:00",
                        account_id="A-SHARED-NAME",
                        amount=5000,
                    ),
                )
                assert r.status_code == 200
                assert r.json()["balance_after"] == opening - 5000

            await asyncio.gather(*(run_night(i) for i in range(6)))

    asyncio.run(_run())
