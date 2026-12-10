"""Adversarial stress tests for Night Watch request parsing and validation."""

from __future__ import annotations

import asyncio
import copy
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import httpx
import pytest

from night_watch.app import create_app
from night_watch.models import CompiledRule, CompiledRuleset, RuleOutcome
from tests.helpers import (
    StaticTestCompiler,
    make_customer,
    make_session_start,
    make_transfer,
)

TS_DEFAULT = "2026-12-10T22:05:00+06:00"


def _default_ruleset() -> CompiledRuleset:
    return CompiledRuleset(
        version="R-1",
        default_decision="APPROVE",
        default_reason="NONE",
    )


@asynccontextmanager
async def _open_client(
    ruleset: CompiledRuleset | None = None,
) -> AsyncIterator[tuple[httpx.AsyncClient, Any]]:
    compiler = StaticTestCompiler(ruleset or _default_ruleset())
    app = create_app(compiler=compiler)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            yield client, app
    finally:
        app.state.engine.close()


def _make_valid_event(
    event_type: str,
    *,
    session_id: str = "S-1",
    seq: int = 2,
    ts: str = TS_DEFAULT,
) -> dict[str, Any]:
    if event_type == "SESSION_START":
        return make_session_start(session_id, gap_timeout_ms=60, ts=ts)

    base: dict[str, Any] = {
        "session_id": session_id,
        "seq": seq,
        "type": event_type,
        "ts": ts,
        "received_at": ts,
    }
    if event_type == "SESSION_END":
        return base
    if event_type == "RULES_UPDATE":
        return {
            **base,
            "rules": {
                "version": "R-2",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [],
            },
        }
    if event_type == "ANALYST_VERDICT":
        return {**base, "ref_seq": 2, "verdict": "FRAUD"}
    if event_type == "BENEFICIARY_ADD":
        return {
            **base,
            "customer": make_customer("C-1"),
            "beneficiary": {
                "account_id": "X-1",
                "bank": "Brac Bank",
                "name": "Alice",
            },
        }
    if event_type == "DEVICE_CHANGE":
        return {
            **base,
            "customer": make_customer("C-1"),
            "old_device_id": "D-1",
            "new_device_id": "D-2",
        }
    if event_type == "LOGIN":
        return {
            **base,
            "customer": make_customer("C-1"),
            "device_id": "D-1",
            "geo": "Dhaka",
            "success": True,
        }
    if event_type == "PASSWORD_RESET":
        return {
            **base,
            "customer": make_customer("C-1"),
            "device_id": "D-1",
            "method": "OTP",
        }
    if event_type == "SIM_SWAP":
        return {**base, "customer": make_customer("C-1")}
    if event_type == "BILL_PAY":
        return {
            **base,
            "customer": make_customer("C-1"),
            "account_id": "A-1",
            "amount": 500,
            "biller_category": "UTILITY",
        }
    if event_type == "CARD_TXN":
        return {
            **base,
            "customer": make_customer("C-1"),
            "account_id": "A-1",
            "amount": 500,
            "card_id": "CARD-1",
            "merchant": {"id": "M-1", "category": "RETAIL", "country": "BD"},
            "entry_mode": "ONLINE",
        }
    if event_type == "MFS_CASHOUT":
        return {
            **base,
            "customer": make_customer("C-1"),
            "account_id": "A-1",
            "amount": 500,
            "agent_id": "AG-1",
            "geo": "Dhaka",
        }
    if event_type == "REMITTANCE_IN":
        return {
            **base,
            "customer": make_customer("C-1"),
            "account_id": "A-1",
            "amount": 5000,
            "source_country": "UAE",
        }
    if event_type == "SALARY_CREDIT":
        return {
            **base,
            "customer": make_customer("C-1"),
            "account_id": "A-1",
            "amount": 25000,
            "source": "ACME Corp",
        }
    if event_type == "TRANSFER":
        return make_transfer(session_id, seq, ts)
    raise ValueError(f"Unexpected event_type: {event_type}")


async def _start_session(
    client: httpx.AsyncClient,
    session_id: str = "S-1",
    *,
    gap_timeout_ms: int = 60,
    accounts: list[dict[str, Any]] | None = None,
) -> None:
    r = await client.post(
        "/decide",
        json=make_session_start(
            session_id,
            gap_timeout_ms=gap_timeout_ms,
            accounts=accounts,
        ),
    )
    assert r.status_code == 200


# ---------------------------------------------------------------------------
# 1. Malformed JSON (12 items)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw_body",
    [
        pytest.param(b'{"session_id": "S-1", "seq":', id="truncated_object"),
        pytest.param(b'{"session_id": "S-1"} trailing', id="trailing_garbage"),
        pytest.param(b"", id="empty_body"),
        pytest.param(b'{"session_id": "\xff\xfe"}', id="invalid_utf8"),
        pytest.param(b'{"seq": NaN}', id="nan_constant"),
        pytest.param(b'{"seq": Infinity}', id="infinity_constant"),
        pytest.param(b'{"seq": -Infinity}', id="neg_infinity_constant"),
        pytest.param(b"[]", id="json_array"),
        pytest.param(b'"hi"', id="json_string"),
        pytest.param(b"42", id="json_int"),
        pytest.param(b"true", id="json_bool"),
        pytest.param(b"null", id="json_null"),
    ],
)
def test_malformed_json(raw_body: bytes) -> None:
    async def _run() -> None:
        async with _open_client() as (client, _):
            r = await client.post(
                "/decide",
                content=raw_body,
                headers={"Content-Type": "application/json"},
            )
            assert r.status_code == 400
            assert r.json() == {"error": "MALFORMED_JSON"}

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 2. Missing & null required fields across all 15 event types + empty IDs
# ---------------------------------------------------------------------------


def test_missing_and_null_envelope_fields() -> None:
    async def _run() -> None:
        async with _open_client() as (client, _):
            await _start_session(client, "S-ENV")
            base = _make_valid_event("TRANSFER", session_id="S-ENV", seq=2)
            for field in ("session_id", "seq", "type", "ts", "received_at"):
                missing = copy.deepcopy(base)
                del missing[field]
                r1 = await client.post("/decide", json=missing)
                assert r1.status_code == 400, field
                assert r1.json() == {"error": "MISSING_FIELD"}, field

                nulled = copy.deepcopy(base)
                nulled[field] = None
                r2 = await client.post("/decide", json=nulled)
                assert r2.status_code == 400, field
                assert r2.json() == {"error": "MISSING_FIELD"}, field

    asyncio.run(_run())


def test_missing_and_null_session_start_config_fields() -> None:
    async def _run() -> None:
        async with _open_client() as (client, _):
            base = make_session_start("S-CFG", gap_timeout_ms=60)

            # Top-level config missing / null / non-dict
            for bad in (None, "not-a-dict", []):
                ev = copy.deepcopy(base)
                ev["config"] = bad
                r = await client.post("/decide", json=ev)
                assert r.status_code == 400
                expected = "MISSING_FIELD" if bad is None else "INVALID_FIELD"
                assert r.json() == {"error": expected}
            ev_no_cfg = copy.deepcopy(base)
            del ev_no_cfg["config"]
            r = await client.post("/decide", json=ev_no_cfg)
            assert r.status_code == 400
            assert r.json() == {"error": "MISSING_FIELD"}

            # Required config keys missing / null
            for field in (
                "night_start",
                "night_end",
                "hold_capacity_per_hour",
                "gap_timeout_ms",
                "accounts",
                "rules",
            ):
                missing = copy.deepcopy(base)
                del missing["config"][field]
                r1 = await client.post("/decide", json=missing)
                assert r1.status_code == 400, field
                assert r1.json() == {"error": "MISSING_FIELD"}, field

                nulled = copy.deepcopy(base)
                nulled["config"][field] = None
                r2 = await client.post("/decide", json=nulled)
                assert r2.status_code == 400, field
                assert r2.json() == {"error": "MISSING_FIELD"}, field

            # Non-list accounts, non-dict account element, non-dict rules
            for bad_accounts in ({}, "A-1", 123, [None], ["A-1"]):
                ev = copy.deepcopy(base)
                ev["config"]["accounts"] = bad_accounts
                r = await client.post("/decide", json=ev)
                assert r.status_code == 400
                assert r.json() == {"error": "INVALID_FIELD"}

            for bad_rules in ([], "rules"):
                ev = copy.deepcopy(base)
                ev["config"]["rules"] = bad_rules
                r = await client.post("/decide", json=ev)
                assert r.status_code == 400
                assert r.json() == {"error": "INVALID_FIELD"}

            # Account entry missing / null fields
            for acc_field in ("account_id", "customer_id", "balance"):
                missing = copy.deepcopy(base)
                del missing["config"]["accounts"][0][acc_field]
                r1 = await client.post("/decide", json=missing)
                assert r1.status_code == 400, acc_field
                assert r1.json() == {"error": "MISSING_FIELD"}, acc_field

                nulled = copy.deepcopy(base)
                nulled["config"]["accounts"][0][acc_field] = None
                r2 = await client.post("/decide", json=nulled)
                assert r2.status_code == 400, acc_field
                assert r2.json() == {"error": "MISSING_FIELD"}, acc_field

    asyncio.run(_run())


def test_missing_and_null_nested_customer_fields() -> None:
    async def _run() -> None:
        async with _open_client() as (client, _):
            await _start_session(client, "S-CUST")
            base = _make_valid_event("SIM_SWAP", session_id="S-CUST", seq=2)

            for field in (
                "id",
                "segment",
                "age_band",
                "account_age_days",
                "last_active_days",
                "avg_monthly_out",
                "home_geo",
            ):
                missing = copy.deepcopy(base)
                del missing["customer"][field]
                r1 = await client.post("/decide", json=missing)
                assert r1.status_code == 400, field
                assert r1.json() == {"error": "MISSING_FIELD"}, field

                nulled = copy.deepcopy(base)
                nulled["customer"][field] = None
                r2 = await client.post("/decide", json=nulled)
                assert r2.status_code == 400, field
                assert r2.json() == {"error": "MISSING_FIELD"}, field

    asyncio.run(_run())


_BODY_FIELD_CASES: list[tuple[str, tuple[tuple[str, ...], ...]]] = [
    ("RULES_UPDATE", (("rules",),)),
    ("ANALYST_VERDICT", (("ref_seq",), ("verdict",))),
    (
        "BENEFICIARY_ADD",
        (
            ("customer",),
            ("beneficiary",),
            ("beneficiary", "account_id"),
            ("beneficiary", "bank"),
            ("beneficiary", "name"),
        ),
    ),
    ("DEVICE_CHANGE", (("customer",), ("old_device_id",), ("new_device_id",))),
    ("LOGIN", (("customer",), ("device_id",), ("geo",), ("success",))),
    ("PASSWORD_RESET", (("customer",), ("device_id",), ("method",))),
    ("SIM_SWAP", (("customer",),)),
    ("BILL_PAY", (("customer",), ("account_id",), ("amount",), ("biller_category",))),
    (
        "CARD_TXN",
        (
            ("customer",),
            ("account_id",),
            ("amount",),
            ("card_id",),
            ("merchant",),
            ("merchant", "id"),
            ("merchant", "category"),
            ("merchant", "country"),
            ("entry_mode",),
        ),
    ),
    ("MFS_CASHOUT", (("customer",), ("account_id",), ("amount",), ("agent_id",), ("geo",))),
    ("REMITTANCE_IN", (("customer",), ("account_id",), ("amount",), ("source_country",))),
    ("SALARY_CREDIT", (("customer",), ("account_id",), ("amount",), ("source",))),
    (
        "TRANSFER",
        (
            ("customer",),
            ("account_id",),
            ("amount",),
            ("rail",),
            ("device_id",),
            ("geo",),
            ("counterparty",),
            ("counterparty", "account_id"),
            ("counterparty", "bank"),
            ("counterparty", "name"),
        ),
    ),
]


def _delete_path(obj: dict[str, Any], path: tuple[str, ...]) -> None:
    cur = obj
    for key in path[:-1]:
        cur = cur[key]
    del cur[path[-1]]


def _set_path(obj: dict[str, Any], path: tuple[str, ...], val: Any) -> None:
    cur = obj
    for key in path[:-1]:
        cur = cur[key]
    cur[path[-1]] = val


@pytest.mark.parametrize(
    ("event_type", "paths"),
    [pytest.param(et, paths, id=et) for et, paths in _BODY_FIELD_CASES],
)
def test_missing_and_null_event_body_fields(
    event_type: str, paths: tuple[tuple[str, ...], ...]
) -> None:
    async def _run() -> None:
        sid = f"S-BODY-{event_type}"
        async with _open_client() as (client, _):
            await _start_session(client, sid)
            base = _make_valid_event(event_type, session_id=sid, seq=2)
            for path in paths:
                missing = copy.deepcopy(base)
                _delete_path(missing, path)
                r1 = await client.post("/decide", json=missing)
                assert r1.status_code == 400, f"{event_type}:{path}"
                assert r1.json() == {"error": "MISSING_FIELD"}, f"{event_type}:{path}"

                nulled = copy.deepcopy(base)
                _set_path(nulled, path, None)
                r2 = await client.post("/decide", json=nulled)
                assert r2.status_code == 400, f"{event_type}:{path}"
                assert r2.json() == {"error": "MISSING_FIELD"}, f"{event_type}:{path}"

    asyncio.run(_run())


def test_session_end_minimal_envelope_accepted() -> None:
    async def _run() -> None:
        async with _open_client() as (client, _):
            await _start_session(client, "S-END")
            r = await client.post(
                "/decide",
                json=_make_valid_event("SESSION_END", session_id="S-END", seq=2),
            )
            assert r.status_code == 200
            assert r.json()["decision"] == "ACK"

    asyncio.run(_run())


def test_counterparty_first_seen_missing_key_vs_null() -> None:
    async def _run() -> None:
        async with _open_client() as (client, _):
            await _start_session(client, "S-FS")

            missing_key = _make_valid_event("TRANSFER", session_id="S-FS", seq=2)
            del missing_key["counterparty"]["first_seen"]
            r1 = await client.post("/decide", json=missing_key)
            assert r1.status_code == 400
            assert r1.json() == {"error": "MISSING_FIELD"}

            null_key = _make_valid_event("TRANSFER", session_id="S-FS", seq=2)
            null_key["counterparty"]["first_seen"] = None
            r2 = await client.post("/decide", json=null_key)
            assert r2.status_code == 200

    asyncio.run(_run())


def test_empty_string_ids_rejected() -> None:
    async def _run() -> None:
        async with _open_client() as (client, _):
            # Empty session_id on SESSION_START
            bad_start = make_session_start("", gap_timeout_ms=60)
            r = await client.post("/decide", json=bad_start)
            assert r.status_code == 400
            assert r.json() == {"error": "INVALID_FIELD"}

            # Empty account_id / customer_id inside config.accounts
            for cfg_id_key in ("account_id", "customer_id"):
                s = make_session_start("S-ID-CFG", gap_timeout_ms=60)
                s["config"]["accounts"][0][cfg_id_key] = ""
                r = await client.post("/decide", json=s)
                assert r.status_code == 400, cfg_id_key
                assert r.json() == {"error": "INVALID_FIELD"}, cfg_id_key

            await _start_session(client, "S-IDS")
            cases: list[tuple[str, tuple[str, ...]]] = [
                ("TRANSFER", ("session_id",)),
                ("TRANSFER", ("account_id",)),
                ("TRANSFER", ("customer", "id")),
                ("TRANSFER", ("device_id",)),
                ("TRANSFER", ("counterparty", "account_id")),
                ("CARD_TXN", ("card_id",)),
                ("CARD_TXN", ("merchant", "id")),
                ("MFS_CASHOUT", ("agent_id",)),
                ("BENEFICIARY_ADD", ("beneficiary", "account_id")),
                ("DEVICE_CHANGE", ("old_device_id",)),
                ("DEVICE_CHANGE", ("new_device_id",)),
            ]
            for event_type, path in cases:
                ev = _make_valid_event(event_type, session_id="S-IDS", seq=2)
                _set_path(ev, path, "")
                r = await client.post("/decide", json=ev)
                assert r.status_code == 400, f"{event_type}:{path}"
                assert r.json() == {"error": "INVALID_FIELD"}, f"{event_type}:{path}"

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 3. Strict type & boundary violations
# ---------------------------------------------------------------------------


def _int_field_probes() -> list[tuple[str, str, tuple[str, ...]]]:
    """Return (label, event_type, path) for all 9 integer fields in the schema."""
    return [
        ("seq", "TRANSFER", ("seq",)),
        ("amount", "TRANSFER", ("amount",)),
        ("balance", "SESSION_START", ("config", "accounts", "0", "balance")),
        ("hold_capacity_per_hour", "SESSION_START", ("config", "hold_capacity_per_hour")),
        ("gap_timeout_ms", "SESSION_START", ("config", "gap_timeout_ms")),
        ("ref_seq", "ANALYST_VERDICT", ("ref_seq",)),
        ("account_age_days", "TRANSFER", ("customer", "account_age_days")),
        ("last_active_days", "TRANSFER", ("customer", "last_active_days")),
        ("avg_monthly_out", "TRANSFER", ("customer", "avg_monthly_out")),
    ]


def _set_probe_value(ev: dict[str, Any], path: tuple[str, ...], val: Any) -> None:
    cur: Any = ev
    for part in path[:-1]:
        cur = cur[int(part)] if part.isdigit() else cur[part]
    last = path[-1]
    cur[int(last) if last.isdigit() else last] = val


def test_bool_rejected_on_all_integer_fields() -> None:
    async def _run() -> None:
        async with _open_client() as (client, _):
            await _start_session(client, "S-BOOL-INT")
            for label, event_type, path in _int_field_probes():
                sid = "S-BOOL-NEW" if event_type == "SESSION_START" else "S-BOOL-INT"
                for bad_bool in (True, False):
                    ev = _make_valid_event(event_type, session_id=sid, seq=2)
                    _set_probe_value(ev, path, bad_bool)
                    r = await client.post("/decide", json=ev)
                    assert r.status_code == 400, f"{label}={bad_bool}"
                    assert r.json() == {"error": "INVALID_FIELD"}, f"{label}={bad_bool}"

    asyncio.run(_run())


def test_float_and_string_rejected_on_all_integer_fields() -> None:
    async def _run() -> None:
        async with _open_client() as (client, _):
            await _start_session(client, "S-NUM-INT")
            for label, event_type, path in _int_field_probes():
                sid = "S-NUM-NEW" if event_type == "SESSION_START" else "S-NUM-INT"
                for bad_val in (100.0, 1.5, "100"):
                    ev = _make_valid_event(event_type, session_id=sid, seq=2)
                    _set_probe_value(ev, path, bad_val)
                    r = await client.post("/decide", json=ev)
                    assert r.status_code == 400, f"{label}={bad_val!r}"
                    assert r.json() == {"error": "INVALID_FIELD"}, f"{label}={bad_val!r}"

    asyncio.run(_run())


def test_integer_boundary_violations_and_zero_allowed() -> None:
    async def _run() -> None:
        async with _open_client() as (client, _):
            # SESSION_START with seq=2 or seq=0 rejected
            for bad_start_seq in (0, 2, -1):
                s = make_session_start("S-BND-START", gap_timeout_ms=60)
                s["seq"] = bad_start_seq
                r = await client.post("/decide", json=s)
                assert r.status_code == 400
                assert r.json() == {"error": "INVALID_FIELD"}

            # Negative values rejected for >=0 config/account fields
            for path in (
                ("config", "hold_capacity_per_hour"),
                ("config", "gap_timeout_ms"),
                ("config", "accounts", "0", "balance"),
            ):
                s = make_session_start("S-BND-NEG", gap_timeout_ms=60)
                _set_probe_value(s, path, -1)
                r = await client.post("/decide", json=s)
                assert r.status_code == 400, path
                assert r.json() == {"error": "INVALID_FIELD"}, path

            # Zero IS valid for hold_capacity_per_hour, gap_timeout_ms, balance
            s_zero = make_session_start(
                "S-BND-ZERO",
                hold_capacity_per_hour=0,
                gap_timeout_ms=0,
                accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 0}],
            )
            r = await client.post("/decide", json=s_zero)
            assert r.status_code == 200

            # seq=0 and seq=-5 rejected
            for bad_seq in (0, -5):
                ev = _make_valid_event("TRANSFER", session_id="S-BND-ZERO", seq=bad_seq)
                r = await client.post("/decide", json=ev)
                assert r.status_code == 400
                assert r.json() == {"error": "INVALID_FIELD"}

            # ref_seq=0 and ref_seq=-1 rejected
            for bad_ref in (0, -1):
                ev = _make_valid_event("ANALYST_VERDICT", session_id="S-BND-ZERO", seq=2)
                ev["ref_seq"] = bad_ref
                r = await client.post("/decide", json=ev)
                assert r.status_code == 400
                assert r.json() == {"error": "INVALID_FIELD"}

            # amount=0 and amount=-1 rejected across all 6 money types
            for money_type in (
                "TRANSFER",
                "MFS_CASHOUT",
                "CARD_TXN",
                "BILL_PAY",
                "SALARY_CREDIT",
                "REMITTANCE_IN",
            ):
                for bad_amt in (0, -1):
                    ev = _make_valid_event(money_type, session_id="S-BND-ZERO", seq=2)
                    ev["amount"] = bad_amt
                    r = await client.post("/decide", json=ev)
                    assert r.status_code == 400, f"{money_type}:{bad_amt}"
                    assert r.json() == {"error": "INVALID_FIELD"}, f"{money_type}:{bad_amt}"

            # Negative customer int fields rejected; 0 accepted
            for cust_field in ("account_age_days", "last_active_days", "avg_monthly_out"):
                bad_ev = _make_valid_event("SIM_SWAP", session_id="S-BND-ZERO", seq=2)
                bad_ev["customer"][cust_field] = -1
                r = await client.post("/decide", json=bad_ev)
                assert r.status_code == 400, cust_field
                assert r.json() == {"error": "INVALID_FIELD"}, cust_field

            ok_ev = _make_valid_event("SIM_SWAP", session_id="S-BND-ZERO", seq=2)
            ok_ev["customer"]["account_age_days"] = 0
            ok_ev["customer"]["last_active_days"] = 0
            ok_ev["customer"]["avg_monthly_out"] = 0
            r = await client.post("/decide", json=ok_ev)
            assert r.status_code == 200

    asyncio.run(_run())


def test_invalid_enum_case_whitespace_and_type() -> None:
    async def _run() -> None:
        async with _open_client() as (client, _):
            await _start_session(client, "S-ENUM")

            bad_cases: list[tuple[str, tuple[str, ...], Any]] = [
                ("TRANSFER", ("rail",), "npsb"),
                ("TRANSFER", ("rail",), " NPSB"),
                ("TRANSFER", ("rail",), 123),
                ("CARD_TXN", ("entry_mode",), "POS "),
                ("CARD_TXN", ("entry_mode",), "online"),
                ("ANALYST_VERDICT", ("verdict",), "fraud"),
                ("ANALYST_VERDICT", ("verdict",), "LEGIT "),
                ("SIM_SWAP", ("customer", "segment"), "elderly"),
                ("SIM_SWAP", ("customer", "segment"), True),
                ("SIM_SWAP", ("customer", "age_band"), "18_25"),
                ("SIM_SWAP", ("customer", "age_band"), "60+ "),
            ]
            for event_type, path, bad_val in bad_cases:
                ev = _make_valid_event(event_type, session_id="S-ENUM", seq=2)
                _set_path(ev, path, bad_val)
                r = await client.post("/decide", json=ev)
                assert r.status_code == 400, f"{event_type}:{path}={bad_val!r}"
                assert r.json() == {"error": "INVALID_FIELD"}, f"{event_type}:{path}={bad_val!r}"

    asyncio.run(_run())


def test_non_bool_success_and_non_string_memo() -> None:
    async def _run() -> None:
        async with _open_client() as (client, _):
            await _start_session(client, "S-BOOL-MEMO")

            for bad_success in (1, 0, "true", "false"):
                ev = _make_valid_event("LOGIN", session_id="S-BOOL-MEMO", seq=2)
                ev["success"] = bad_success
                r = await client.post("/decide", json=ev)
                assert r.status_code == 400, bad_success
                assert r.json() == {"error": "INVALID_FIELD"}, bad_success

            for money_type in ("TRANSFER", "MFS_CASHOUT"):
                for bad_memo in (123, True, ["hi"], {"k": "v"}):
                    ev = _make_valid_event(money_type, session_id="S-BOOL-MEMO", seq=2)
                    ev["memo"] = bad_memo
                    r = await client.post("/decide", json=ev)
                    assert r.status_code == 400, f"{money_type}:{bad_memo!r}"
                    assert r.json() == {"error": "INVALID_FIELD"}

            # Explicit null memo and omitted memo are both valid
            ev_null = _make_valid_event("TRANSFER", session_id="S-BOOL-MEMO", seq=2)
            ev_null["memo"] = None
            r1 = await client.post("/decide", json=ev_null)
            assert r1.status_code == 200

            ev_omit = _make_valid_event("MFS_CASHOUT", session_id="S-BOOL-MEMO", seq=3)
            ev_omit.pop("memo", None)
            r2 = await client.post("/decide", json=ev_omit)
            assert r2.status_code == 200

    asyncio.run(_run())


def test_malformed_timestamps() -> None:
    async def _run() -> None:
        bad_timestamps: list[Any] = [
            "2026-12-10T22:00:00",
            "2026-12-10T22:00:00.123Z",
            "2026-12-10T22:00:00.123+06:00",
            "2026-12-10 22:00:00+06:00",
            "2026-12-10t22:00:00z",
            "2026-02-29T22:00:00+06:00",
            "2026-02-30T22:00:00+06:00",
            "2026-12-10T24:00:00+06:00",
            "2026-12-10T22:60:00+06:00",
            "2026-12-10T22:00:00+25:00",
            "2026-12-10T22:00:00+24:00",
            1733846400,
        ]
        async with _open_client() as (client, _):
            await _start_session(client, "S-TS")
            for bad_ts in bad_timestamps:
                for env_field in ("ts", "received_at"):
                    ev = _make_valid_event("SIM_SWAP", session_id="S-TS", seq=2)
                    ev[env_field] = bad_ts
                    r = await client.post("/decide", json=ev)
                    assert r.status_code == 400, f"{env_field}={bad_ts!r}"
                    assert r.json() == {"error": "INVALID_FIELD"}, f"{env_field}={bad_ts!r}"

                for cfg_field in ("night_start", "night_end"):
                    s = make_session_start("S-TS-CFG", gap_timeout_ms=60)
                    s["config"][cfg_field] = bad_ts
                    r = await client.post("/decide", json=s)
                    assert r.status_code == 400, f"{cfg_field}={bad_ts!r}"
                    assert r.json() == {"error": "INVALID_FIELD"}, f"{cfg_field}={bad_ts!r}"

    asyncio.run(_run())


def test_invalid_and_valid_first_seen_dates() -> None:
    async def _run() -> None:
        async with _open_client() as (client, _):
            await _start_session(client, "S-DATE")

            for bad_date in ("2026-13-01", "2026-02-29", "10-12-2026", "", 20261210):
                ev = _make_valid_event("TRANSFER", session_id="S-DATE", seq=2)
                ev["counterparty"]["first_seen"] = bad_date
                r = await client.post("/decide", json=ev)
                assert r.status_code == 400, bad_date
                assert r.json() == {"error": "INVALID_FIELD"}, bad_date

            # Valid leap-year date accepted
            ok = _make_valid_event("TRANSFER", session_id="S-DATE", seq=2)
            ok["counterparty"]["first_seen"] = "2024-02-29"
            r = await client.post("/decide", json=ok)
            assert r.status_code == 200

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 4. UNKNOWN_TYPE, UNKNOWN_SESSION, UNKNOWN_ACCOUNT
# ---------------------------------------------------------------------------


def test_unknown_type_variants_and_precedence() -> None:
    async def _run() -> None:
        async with _open_client() as (client, _):
            # Unknown session + unknown type -> UNKNOWN_TYPE (envelope validated first)
            for bad_type in ("CRYPTO_WIRE", "", "transfer"):
                r = await client.post(
                    "/decide",
                    json={
                        "session_id": "S-NONEXISTENT",
                        "seq": 1,
                        "type": bad_type,
                        "ts": TS_DEFAULT,
                        "received_at": TS_DEFAULT,
                    },
                )
                assert r.status_code == 400, bad_type
                assert r.json() == {"error": "UNKNOWN_TYPE"}, bad_type

            # Non-string type -> INVALID_FIELD (not UNKNOWN_TYPE)
            r_int = await client.post(
                "/decide",
                json={
                    "session_id": "S-NONEXISTENT",
                    "seq": 1,
                    "type": 123,
                    "ts": TS_DEFAULT,
                    "received_at": TS_DEFAULT,
                },
            )
            assert r_int.status_code == 400
            assert r_int.json() == {"error": "INVALID_FIELD"}

    asyncio.run(_run())


@pytest.mark.parametrize(
    "event_type",
    ["TRANSFER", "RULES_UPDATE", "ANALYST_VERDICT", "SESSION_END", "LOGIN"],
)
def test_unknown_session_across_event_types(event_type: str) -> None:
    async def _run() -> None:
        async with _open_client() as (client, _):
            ev = _make_valid_event(event_type, session_id="S-GHOST", seq=2)
            r = await client.post("/decide", json=ev)
            assert r.status_code == 400
            assert r.json() == {"error": "UNKNOWN_SESSION"}

    asyncio.run(_run())


@pytest.mark.parametrize(
    "money_type",
    [
        "TRANSFER",
        "MFS_CASHOUT",
        "CARD_TXN",
        "BILL_PAY",
        "SALARY_CREDIT",
        "REMITTANCE_IN",
    ],
)
def test_unknown_account_across_all_money_types(money_type: str) -> None:
    async def _run() -> None:
        sid = f"S-UNK-ACC-{money_type}"
        async with _open_client() as (client, _):
            await _start_session(client, sid)
            ev = _make_valid_event(money_type, session_id=sid, seq=2)
            ev["account_id"] = "A-UNKNOWN"
            r = await client.post("/decide", json=ev)
            assert r.status_code == 400
            assert r.json() == {"error": "UNKNOWN_ACCOUNT"}

    asyncio.run(_run())


def test_internal_vs_external_transfer_counterparty_account() -> None:
    async def _run() -> None:
        async with _open_client() as (client, _):
            await _start_session(client, "S-RAIL")

            # INTERNAL with unknown counterparty.account_id -> UNKNOWN_ACCOUNT
            bad_int = make_transfer(
                "S-RAIL",
                2,
                TS_DEFAULT,
                rail="INTERNAL",
                cp_account_id="X-NOT-IN-BANK",
            )
            r1 = await client.post("/decide", json=bad_int)
            assert r1.status_code == 400
            assert r1.json() == {"error": "UNKNOWN_ACCOUNT"}

            # INTERNAL with known counterparty.account_id (A-2) -> 200
            ok_int = make_transfer(
                "S-RAIL",
                2,
                TS_DEFAULT,
                rail="INTERNAL",
                cp_account_id="A-2",
            )
            r2 = await client.post("/decide", json=ok_int)
            assert r2.status_code == 200

            # Non-INTERNAL rails with unknown counterparty.account_id -> 200
            for idx, rail in enumerate(("NPSB", "BEFTN", "RTGS"), start=3):
                ok_ext = make_transfer(
                    "S-RAIL",
                    idx,
                    TS_DEFAULT,
                    rail=rail,
                    cp_account_id="X-EXT-999",
                )
                r = await client.post("/decide", json=ok_ext)
                assert r.status_code == 200, rail

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 5. State-safety & extra fields
# ---------------------------------------------------------------------------


def test_failed_session_start_leaves_no_session() -> None:
    async def _run() -> None:
        async with _open_client() as (client, app):
            bad_start = make_session_start("S-FAIL-START", gap_timeout_ms=60)
            bad_start["config"]["accounts"][0]["balance"] = -10
            r1 = await client.post("/decide", json=bad_start)
            assert r1.status_code == 400
            assert r1.json() == {"error": "INVALID_FIELD"}
            assert "S-FAIL-START" not in app.state.engine.sessions

            # Subsequent TRANSFER sees UNKNOWN_SESSION
            r2 = await client.post(
                "/decide",
                json=make_transfer("S-FAIL-START", 2, TS_DEFAULT),
            )
            assert r2.status_code == 400
            assert r2.json() == {"error": "UNKNOWN_SESSION"}

            # Subsequent valid SESSION_START succeeds cleanly
            await _start_session(client, "S-FAIL-START")

    asyncio.run(_run())


def test_interleaved_400_errors_preserve_seq_balance_and_history() -> None:
    async def _run() -> None:
        # Rule fires HOLD only when account.balance is still exactly 100000.
        ruleset = CompiledRuleset(
            version="R-BAL",
            default_decision="APPROVE",
            default_reason="NONE",
            rules=(
                CompiledRule(
                    id="R-CHECK-BAL",
                    priority=1,
                    enabled=True,
                    when={"fact": "account.balance", "op": "eq", "value": 100000},
                    then=RuleOutcome(decision="HOLD", reason="NONE", freeze=False),
                    stop=True,
                ),
            ),
        )
        async with _open_client(ruleset=ruleset) as (client, app):
            await _start_session(client, "S-SAFE")
            session = app.state.engine.sessions["S-SAFE"]

            # Fire a gauntlet of 400s targeting seq=2 and A-1
            bad_requests: list[tuple[bytes | None, dict[str, Any] | None, str]] = [
                (b"{bad", None, "MALFORMED_JSON"),
                (
                    None,
                    {
                        "session_id": "S-SAFE",
                        "seq": 2,
                        "type": "BOGUS",
                        "ts": TS_DEFAULT,
                        "received_at": TS_DEFAULT,
                    },
                    "UNKNOWN_TYPE",
                ),
                (
                    None,
                    make_transfer("S-SAFE", 2, TS_DEFAULT, amount=0),
                    "INVALID_FIELD",
                ),
                (
                    None,
                    make_transfer(
                        "S-SAFE",
                        2,
                        TS_DEFAULT,
                        rail="INTERNAL",
                        cp_account_id="X-NOPE",
                    ),
                    "UNKNOWN_ACCOUNT",
                ),
            ]
            ev_missing = make_transfer("S-SAFE", 2, TS_DEFAULT)
            del ev_missing["rail"]
            bad_requests.append((None, ev_missing, "MISSING_FIELD"))

            for raw, payload, err in bad_requests:
                if raw is not None:
                    r = await client.post("/decide", content=raw)
                else:
                    r = await client.post("/decide", json=payload)
                assert r.status_code == 400
                assert r.json() == {"error": err}

            # State untouched: next_seq still 2, responses still only {1}
            assert session.next_seq == 2
            assert sorted(session.responses.keys()) == [1]

            # Valid seq=2 sees untouched balance == 100000 (triggers HOLD)
            r_ok2 = await client.post(
                "/decide",
                json=make_transfer("S-SAFE", 2, TS_DEFAULT, amount=10000),
            )
            assert r_ok2.status_code == 200
            assert r_ok2.json()["decision"] == "HOLD"

            # Valid seq=3 sees balance == 90000 (APPROVE)
            r_ok3 = await client.post(
                "/decide",
                json=make_transfer("S-SAFE", 3, TS_DEFAULT, amount=1000),
            )
            assert r_ok3.status_code == 200
            assert r_ok3.json()["decision"] == "APPROVE"
            assert session.next_seq == 4
            assert sorted(session.responses.keys()) == [1, 2, 3]

    asyncio.run(_run())


def test_interleaved_400_error_does_not_corrupt_ooo_gap_buffer() -> None:
    async def _run() -> None:
        async with _open_client() as (client, app):
            await _start_session(client, "S-OOO-400", gap_timeout_ms=100)
            session = app.state.engine.sessions["S-OOO-400"]

            # Send seq=3 out of order first (waits for seq=2)
            task_seq3 = asyncio.create_task(
                client.post(
                    "/decide",
                    json=make_transfer("S-OOO-400", 3, "2026-12-10T22:06:00+06:00"),
                )
            )
            await asyncio.sleep(0.01)
            assert 3 in session.buffer
            assert session.next_seq == 2

            # Interleave invalid seq=2 -> must fail 400 without touching buffer or next_seq
            bad_seq2 = make_transfer("S-OOO-400", 2, TS_DEFAULT, rail="INVALID_RAIL")
            r_bad = await client.post("/decide", json=bad_seq2)
            assert r_bad.status_code == 400
            assert r_bad.json() == {"error": "INVALID_FIELD"}
            assert 3 in session.buffer
            assert session.next_seq == 2

            # Now send valid seq=2; both seq=2 and buffered seq=3 complete in order
            r_seq2 = await client.post(
                "/decide",
                json=make_transfer("S-OOO-400", 2, TS_DEFAULT),
            )
            r_seq3 = await task_seq3
            assert r_seq2.status_code == 200
            assert r_seq3.status_code == 200
            assert session.next_seq == 4
            assert sorted(session.responses.keys()) == [1, 2, 3]

    asyncio.run(_run())


def test_extra_unlisted_fields_ignored_on_valid_events() -> None:
    async def _run() -> None:
        async with _open_client() as (client, _):
            start = make_session_start("S-EXTRA", gap_timeout_ms=60)
            start["extra_envelope"] = {"nested": 123}
            start["config"]["extra_cfg"] = "ignored"
            start["config"]["accounts"][0]["extra_acc"] = True
            r1 = await client.post("/decide", json=start)
            assert r1.status_code == 200

            tr = _make_valid_event("TRANSFER", session_id="S-EXTRA", seq=2)
            tr["extra_top"] = [1, 2, 3]
            tr["customer"]["extra_cust"] = "x"
            tr["counterparty"]["extra_cp"] = 99
            r2 = await client.post("/decide", json=tr)
            assert r2.status_code == 200

            ben = _make_valid_event("BENEFICIARY_ADD", session_id="S-EXTRA", seq=3)
            ben["beneficiary"]["extra_ben"] = "y"
            r3 = await client.post("/decide", json=ben)
            assert r3.status_code == 200

            card = _make_valid_event("CARD_TXN", session_id="S-EXTRA", seq=4)
            card["merchant"]["extra_merch"] = "z"
            r4 = await client.post("/decide", json=card)
            assert r4.status_code == 200

    asyncio.run(_run())
