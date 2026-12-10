"""Duplicate detection ignores received_at; gap waits never stack up; trickling events are not skipped."""

from __future__ import annotations

import asyncio
import time

import httpx

from night_watch.app import create_app
from tests.helpers import make_session_start, make_transfer


def _client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


def test_duplicate_with_different_received_at_is_still_a_duplicate() -> None:
    async def _run() -> None:
        async with _client(create_app()) as client:
            await client.post("/decide", json=make_session_start("S-DUP"))
            ev2 = make_transfer("S-DUP", 2, "2026-12-10T22:01:00+06:00", amount=1000)
            r1 = await client.post("/decide", json=ev2)
            assert r1.status_code == 200

            # Same event re-delivered later by the network: only received_at differs.
            ev2_late = dict(ev2, received_at="2026-12-10T22:01:07+06:00")
            r2 = await client.post("/decide", json=ev2_late)
            assert (r2.status_code, r2.json()) == (200, r1.json())

            # A real difference is still a mismatch.
            r3 = await client.post("/decide", json=dict(ev2, amount=1001))
            assert (r3.status_code, r3.json()) == (409, {"error": "PAYLOAD_MISMATCH"})

    asyncio.run(_run())


def test_separate_lost_events_cost_one_timeout_not_one_each() -> None:
    """Seq 2 and 4 are lost; 3 and 5 arrive together. Old behaviour: 5 waited 2 timeouts."""
    timeout_s = 0.3

    async def _run() -> None:
        async with _client(create_app()) as client:
            await client.post(
                "/decide", json=make_session_start("S-STACK", gap_timeout_ms=int(timeout_s * 1000))
            )
            ev3 = make_transfer("S-STACK", 3, "2026-12-10T22:02:00+06:00", amount=1000)
            ev5 = make_transfer("S-STACK", 5, "2026-12-10T22:04:00+06:00", amount=2000)

            start = time.perf_counter()
            r3, r5 = await asyncio.gather(
                client.post("/decide", json=ev3), client.post("/decide", json=ev5)
            )
            elapsed = time.perf_counter() - start

            assert r3.json()["balance_after"] == 99000
            assert r5.json()["balance_after"] == 97000
            # One timeout (~0.3 s), not two (~0.6 s).
            assert elapsed < timeout_s * 1.6, f"gap waits stacked: {elapsed:.3f}s"

            for seq in (2, 4):
                late = make_transfer("S-STACK", seq, "2026-12-10T22:01:00+06:00")
                r = await client.post("/decide", json=late)
                assert (r.status_code, r.json()) == (409, {"error": "STALE_SEQ"})

    asyncio.run(_run())


def test_trickling_events_are_not_given_up_on() -> None:
    """Seq 6 arrives first; 2..5 then arrive one by one, each 0.1 s apart (0.4 s total).

    Total spread is longer than the 0.25 s gap timeout, but the night is never quiet
    for that long, so nothing may be skipped.
    """

    async def _run() -> None:
        async with _client(create_app()) as client:
            await client.post("/decide", json=make_session_start("S-TRK", gap_timeout_ms=250))

            async def send(delay: float, seq: int) -> httpx.Response:
                await asyncio.sleep(delay)
                ev = make_transfer("S-TRK", seq, f"2026-12-10T22:0{seq}:00+06:00", amount=1000)
                return await client.post("/decide", json=ev)

            results = await asyncio.gather(
                send(0.0, 6), send(0.1, 2), send(0.2, 3), send(0.3, 4), send(0.4, 5)
            )
            by_seq = dict(zip((6, 2, 3, 4, 5), results))
            for seq, r in by_seq.items():
                assert r.status_code == 200, (seq, r.json())
            assert by_seq[6].json()["balance_after"] == 95000

    asyncio.run(_run())
