"""Validation tests covering all HTTP 400 error codes and state-safety guarantees."""

from __future__ import annotations

import asyncio

import httpx

from night_watch.app import create_app
from tests.helpers import make_customer, make_session_start, make_transfer


def test_all_400_validation_errors_and_seq_preservation() -> None:
    async def _run() -> None:
        app = create_app()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # 1. MALFORMED_JSON
            for raw in (b"{bad json", b"[1, 2, 3]", b'"hello"', b'{"x": NaN}'):
                r = await client.post("/decide", content=raw)
                assert r.status_code == 400
                assert r.json() == {"error": "MALFORMED_JSON"}

            # 2. UNKNOWN_SESSION before SESSION_START
            r = await client.post(
                "/decide",
                json=make_transfer("S-NOPE", 2, "2026-12-10T22:10:00+06:00"),
            )
            assert r.status_code == 400
            assert r.json() == {"error": "UNKNOWN_SESSION"}

            # 3. UNKNOWN_TYPE
            r = await client.post(
                "/decide",
                json={
                    "session_id": "S-VAL",
                    "seq": 1,
                    "type": "CRYPTO_WIRE",
                    "ts": "2026-12-10T22:00:00+06:00",
                    "received_at": "2026-12-10T22:00:00+06:00",
                },
            )
            assert r.status_code == 400
            assert r.json() == {"error": "UNKNOWN_TYPE"}

            # Start valid session S-VAL
            start_ev = make_session_start("S-VAL")
            r = await client.post("/decide", json=start_ev)
            assert r.status_code == 200

            # 4. MISSING_FIELD: missing envelope field
            ev = make_transfer("S-VAL", 2, "2026-12-10T22:05:00+06:00")
            del ev["ts"]
            r = await client.post("/decide", json=ev)
            assert r.status_code == 400
            assert r.json() == {"error": "MISSING_FIELD"}

            # MISSING_FIELD: null required field
            ev = make_transfer("S-VAL", 2, "2026-12-10T22:05:00+06:00")
            ev["rail"] = None
            r = await client.post("/decide", json=ev)
            assert r.status_code == 400
            assert r.json() == {"error": "MISSING_FIELD"}

            # MISSING_FIELD: counterparty.first_seen KEY missing (null value is allowed, missing key is not)
            ev = make_transfer("S-VAL", 2, "2026-12-10T22:05:00+06:00")
            del ev["counterparty"]["first_seen"]
            r = await client.post("/decide", json=ev)
            assert r.status_code == 400
            assert r.json() == {"error": "MISSING_FIELD"}

            # 5. INVALID_FIELD: non-positive, float, bool amount
            for bad_amount in (0, -50, 12.5, True, "500"):
                ev = make_transfer("S-VAL", 2, "2026-12-10T22:05:00+06:00")
                ev["amount"] = bad_amount
                r = await client.post("/decide", json=ev)
                assert r.status_code == 400
                assert r.json() == {"error": "INVALID_FIELD"}

            # INVALID_FIELD: bad rail, bad timestamp, bad first_seen date, bool seq, non-str memo
            ev = make_transfer("S-VAL", 2, "2026-12-10T22:05:00+06:00", rail="SWIFT")
            assert (await client.post("/decide", json=ev)).json() == {
                "error": "INVALID_FIELD"
            }

            ev = make_transfer("S-VAL", 2, "2026-12-10 22:05:00")
            assert (await client.post("/decide", json=ev)).json() == {
                "error": "INVALID_FIELD"
            }

            ev = make_transfer(
                "S-VAL", 2, "2026-12-10T22:05:00+06:00", first_seen="2026-02-30"
            )
            assert (await client.post("/decide", json=ev)).json() == {
                "error": "INVALID_FIELD"
            }

            ev = make_transfer("S-VAL", 2, "2026-12-10T22:05:00+06:00")
            ev["seq"] = True
            assert (await client.post("/decide", json=ev)).json() == {
                "error": "INVALID_FIELD"
            }

            ev = make_transfer("S-VAL", 2, "2026-12-10T22:05:00+06:00")
            ev["memo"] = 12345
            assert (await client.post("/decide", json=ev)).json() == {
                "error": "INVALID_FIELD"
            }

            # 6. UNKNOWN_ACCOUNT (source account)
            ev = make_transfer(
                "S-VAL", 2, "2026-12-10T22:05:00+06:00", account_id="A-999"
            )
            r = await client.post("/decide", json=ev)
            assert r.status_code == 400
            assert r.json() == {"error": "UNKNOWN_ACCOUNT"}

            # UNKNOWN_ACCOUNT (INTERNAL transfer with non-Byte-City payee)
            ev = make_transfer(
                "S-VAL",
                2,
                "2026-12-10T22:05:00+06:00",
                rail="INTERNAL",
                cp_account_id="A-999",
            )
            r = await client.post("/decide", json=ev)
            assert r.status_code == 400
            assert r.json() == {"error": "UNKNOWN_ACCOUNT"}

            # 7. Because ALL prior seq=2 events returned 400, seq=2 is STILL unconsumed!
            # Also verify extra unknown fields & null/absent memo are accepted.
            valid_seq2 = make_transfer(
                "S-VAL", 2, "2026-12-10T22:05:00+06:00", amount=2500, memo=None
            )
            valid_seq2["memo"] = None
            valid_seq2["extra_unlisted_field"] = {"ignored": True}
            r = await client.post("/decide", json=valid_seq2)
            assert r.status_code == 200
            assert r.json()["decision"] == "APPROVE"
            assert r.json()["balance_after"] == 97500

    asyncio.run(_run())
