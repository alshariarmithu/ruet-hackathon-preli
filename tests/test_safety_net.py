"""A bug while processing one event must cost only that event: no hang, no stalled night."""

from __future__ import annotations

import asyncio

import httpx

from night_watch.app import create_app
from night_watch.models import CompiledRuleset
from tests.helpers import StaticTestCompiler, make_session_start, make_transfer


def _run(coro):
    return asyncio.run(coro)


def test_crash_in_one_event_does_not_hang_or_stall_the_night(monkeypatch) -> None:
    empty = CompiledRuleset(version="R-1", default_decision="APPROVE", default_reason="NONE")
    app = create_app(compiler=StaticTestCompiler(initial=empty))
    engine = app.state.engine

    async def scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            r = await client.post("/decide", json=make_session_start("S-1"))
            assert r.status_code == 200

            ledger = engine.sessions["S-1"].ledger
            real_process = ledger.process_event

            def flaky(seq, *args, **kwargs):
                if seq == 2:
                    raise RuntimeError("simulated bug")
                return real_process(seq, *args, **kwargs)

            monkeypatch.setattr(ledger, "process_event", flaky)

            ev2 = make_transfer("S-1", 2, "2026-12-10T22:01:00+06:00")
            ev3 = make_transfer("S-1", 3, "2026-12-10T22:02:00+06:00")

            # Both must answer quickly; seq 3 must not wait on the crashed seq 2.
            r2, r3 = await asyncio.wait_for(
                asyncio.gather(client.post("/decide", json=ev2), client.post("/decide", json=ev3)),
                timeout=2.0,
            )
            assert r2.status_code == 500
            assert r2.json() == {"error": "INTERNAL_ERROR"}
            assert r3.status_code == 200
            assert r3.json()["decision"] == "APPROVE"

            # A duplicate of the crashed event repeats the same answer (idempotent).
            r2_dup = await client.post("/decide", json=ev2)
            assert (r2_dup.status_code, r2_dup.json()) == (500, {"error": "INTERNAL_ERROR"})

    _run(scenario())


def test_unexpected_compiler_crash_becomes_compilation_failed() -> None:
    app = create_app(compiler=StaticTestCompiler(initial=RuntimeError("compiler bug")))

    async def scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            r = await client.post("/decide", json=make_session_start("S-2"))
            assert r.status_code == 422
            assert r.json() == {"error": "COMPILATION_FAILED"}
            # The night still exists and runs on the default ruleset.
            r2 = await client.post("/decide", json=make_transfer("S-2", 2, "2026-12-10T22:01:00+06:00"))
            assert r2.status_code == 200
            assert r2.json()["decision"] == "APPROVE"

    _run(scenario())
