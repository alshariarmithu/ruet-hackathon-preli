"""Adversarial stress tests for Night Watch built-in facts, Keyword Table features, and history visibility."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from typing import Any

import httpx
import pytest

from night_watch.app import create_app
from night_watch.features import (
    FEATURE_REGISTRY,
    HistoryStore,
    compute_builtin_fact,
    compute_feature,
)
from night_watch.models import (
    BUILTIN_FACTS,
    CompiledRule,
    CompiledRuleset,
    DHAKA_TZ,
    HistoryEvent,
    RuleOutcome,
)
from tests.helpers import StaticTestCompiler, make_customer, make_session_start, make_transfer


def _dt(s: str) -> datetime:
    return datetime.fromisoformat(s).astimezone(DHAKA_TZ)


def _iso(dt: datetime) -> str:
    return dt.astimezone(DHAKA_TZ).isoformat(timespec="seconds")


def _make_event(
    event_type: str,
    *,
    session_id: str = "S-1",
    seq: int = 2,
    ts: str = "2026-12-10T22:30:00+06:00",
    account_id: str = "A-1",
    cust_id: str = "C-1",
    avg_monthly_out: int = 30000,
    home_geo: str = "Dhaka",
    amount: int = 1000,
    device_id: str = "D-1",
    card_id: str = "CARD-1",
    agent_id: str = "AG-1",
    cp_account_id: str = "X-1",
    first_seen: str | None = None,
    geo: str | None = "Dhaka",
    memo: str | None = "test",
    include_memo: bool = True,
    success: bool = True,
    method: str = "OTP",
    new_device_id: str = "D-NEW",
    old_device_id: str = "D-OLD",
    beneficiary_account_id: str = "X-1",
) -> dict[str, Any]:
    cust = make_customer(
        cust_id,
        avg_monthly_out=avg_monthly_out,
        home_geo=home_geo,
    )
    base: dict[str, Any] = {
        "session_id": session_id,
        "seq": seq,
        "type": event_type,
        "ts": ts,
        "received_at": ts,
    }
    if event_type == "TRANSFER":
        ev = make_transfer(
            session_id,
            seq,
            ts,
            account_id=account_id,
            customer=cust,
            amount=amount,
            device_id=device_id,
            geo=geo if geo is not None else "Dhaka",
            cp_account_id=cp_account_id,
            first_seen=first_seen,
            memo=memo if include_memo else None,
        )
        if geo is None:
            ev["geo"] = None
        if not include_memo:
            ev.pop("memo", None)
        elif memo is None:
            ev["memo"] = None
        return ev
    if event_type == "MFS_CASHOUT":
        ev = {
            **base,
            "customer": cust,
            "account_id": account_id,
            "amount": amount,
            "agent_id": agent_id,
            "geo": geo if geo is not None else "Dhaka",
        }
        if include_memo:
            ev["memo"] = memo
        return ev
    if event_type == "CARD_TXN":
        return {
            **base,
            "customer": cust,
            "account_id": account_id,
            "amount": amount,
            "card_id": card_id,
            "merchant": {"id": "M-1", "category": "RETAIL", "country": "BD"},
            "entry_mode": "ONLINE",
        }
    if event_type == "BILL_PAY":
        return {
            **base,
            "customer": cust,
            "account_id": account_id,
            "amount": amount,
            "biller_category": "UTILITY",
        }
    if event_type == "SALARY_CREDIT":
        return {
            **base,
            "customer": cust,
            "account_id": account_id,
            "amount": amount,
            "source": "ACME Corp",
        }
    if event_type == "LOGIN":
        return {
            **base,
            "customer": cust,
            "device_id": device_id,
            "geo": geo if geo is not None else "Dhaka",
            "success": success,
        }
    if event_type == "DEVICE_CHANGE":
        return {
            **base,
            "customer": cust,
            "old_device_id": old_device_id,
            "new_device_id": new_device_id,
        }
    if event_type == "SIM_SWAP":
        return {**base, "customer": cust}
    if event_type == "PASSWORD_RESET":
        return {
            **base,
            "customer": cust,
            "device_id": device_id,
            "method": method,
        }
    if event_type == "BENEFICIARY_ADD":
        return {
            **base,
            "customer": cust,
            "beneficiary": {
                "account_id": beneficiary_account_id,
                "bank": "Other Bank",
                "name": "Payee",
            },
        }
    raise ValueError(f"Unsupported helper event type: {event_type}")


def _append_hist(history: HistoryStore, seq: int, payload: dict[str, Any], decision: str = "APPROVE") -> None:
    history.append(
        HistoryEvent(
            seq=seq,
            type=payload["type"],
            ts=_dt(payload["ts"]),
            payload=payload,
            decision=decision,
        )
    )


def _ruleset_referencing_facts(fact_names: list[str], version: str = "R-OBS") -> CompiledRuleset:
    """Create a ruleset whose enabled rule references every requested fact via is_missing/gte."""
    children = [{"fact": name, "op": "is_missing"} for name in fact_names]
    rule = CompiledRule(
        id="R-OBS-ALL",
        priority=10,
        enabled=True,
        when={"any": children} if children else {"fact": "event.amount", "op": "gt", "value": 0},
        then=RuleOutcome(decision="APPROVE", reason="NONE", freeze=False),
        stop=False,
    )
    return CompiledRuleset(
        version=version,
        default_decision="APPROVE",
        default_reason="NONE",
        rules=(rule,),
    )


# ---------------------------------------------------------------------------
# 1. Built-in facts: applicability, arithmetic, Dhaka midnight, beneficiary, geo
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "event_type",
    ["TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY", "SALARY_CREDIT"],
)
def test_builtin_facts_applicability_across_event_types(event_type: str) -> None:
    """All 8 built-in facts obey money-out vs TRANSFER-only vs absent-geo applicability."""
    history = HistoryStore()
    add_ts = "2026-12-10T22:05:00+06:00"
    _append_hist(
        history,
        2,
        _make_event("BENEFICIARY_ADD", seq=2, ts=add_ts, cust_id="C-1", beneficiary_account_id="X-FRAUD"),
        decision="ACK",
    )

    now_str = "2026-12-10T22:10:00+06:00"
    now = _dt(now_str)
    payload = _make_event(
        event_type,
        seq=3,
        ts=now_str,
        amount=15000,
        avg_monthly_out=30000,
        cp_account_id="X-FRAUD",
        first_seen="2026-12-01",
    )
    # Even if an adversarial payload attaches an extraneous counterparty object on non-TRANSFER,
    # counterparty.* built-in facts must remain None outside TRANSFER.
    if event_type != "TRANSFER":
        payload["counterparty"] = {
            "account_id": "X-FRAUD",
            "bank": "Other",
            "name": "Payee",
            "first_seen": "2026-12-01",
        }

    confirmed = {"X-FRAUD"}
    vals = {
        name: compute_builtin_fact(name, payload, now, 75000, history, confirmed)
        for name in sorted(BUILTIN_FACTS)
    }

    if event_type == "SALARY_CREDIT":
        assert all(v is None for v in vals.values())
        return

    assert vals["account.balance"] == 75000
    assert vals["txn.hour"] == 22
    assert vals["txn.amount_pct_of_monthly_avg"] == 50

    if event_type in ("CARD_TXN", "BILL_PAY"):
        assert vals["txn.geo_is_home"] is None
    else:
        assert vals["txn.geo_is_home"] is True

    if event_type == "TRANSFER":
        assert vals["counterparty.is_new"] is False
        assert vals["counterparty.first_seen_days"] == 9
        assert vals["counterparty.confirmed_fraud"] is True
        assert vals["counterparty.mins_since_beneficiary_add"] == 5
    else:
        assert vals["counterparty.is_new"] is None
        assert vals["counterparty.first_seen_days"] is None
        assert vals["counterparty.confirmed_fraud"] is None
        assert vals["counterparty.mins_since_beneficiary_add"] is None


def test_builtin_amount_pct_monthly_avg_zero_and_over_64bit_integer_floor() -> None:
    """avg_monthly_out=0 clamps denominator to 1; >64-bit integers use exact floor division."""
    history = HistoryStore()
    now = _dt("2026-12-10T22:00:00+06:00")

    ev_zero = _make_event("TRANSFER", amount=500, avg_monthly_out=0)
    assert (
        compute_builtin_fact(
            "txn.amount_pct_of_monthly_avg", ev_zero, now, 100000, history, set()
        )
        == 50000
    )

    huge_amount = (1 << 65) + 7
    ev_huge = _make_event("MFS_CASHOUT", amount=huge_amount, avg_monthly_out=3)
    expected = (huge_amount * 100) // 3
    actual = compute_builtin_fact(
        "txn.amount_pct_of_monthly_avg", ev_huge, now, 100000, history, set()
    )
    assert isinstance(actual, int)
    assert actual == expected
    # Confirm float division would have drifted due to 53-bit IEEE-754 precision.
    assert actual != int((huge_amount * 100) / 3)


def test_builtin_dhaka_midnight_rollover_hour_and_first_seen_days() -> None:
    """UTC 2026-12-10T18:15:00Z is Dhaka 2026-12-11T00:15:00+06:00 (hour=0, date=Dec 11)."""
    ruleset = _ruleset_referencing_facts(
        ["txn.hour", "counterparty.first_seen_days", "counterparty.is_new"]
    )
    app = create_app(StaticTestCompiler(ruleset))
    try:
        async def _run() -> None:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://testserver"
            ) as client:
                await client.post(
                    "/decide", json=make_session_start("S-MIDNIGHT", gap_timeout_ms=60)
                )

                # Before Dhaka midnight: 23:59:59+06:00 (still Dec 10 in Dhaka)
                r2 = await client.post(
                    "/decide",
                    json=_make_event(
                        "TRANSFER",
                        session_id="S-MIDNIGHT",
                        seq=2,
                        ts="2026-12-10T23:59:59+06:00",
                        first_seen="2026-12-10",
                    ),
                )
                f2 = r2.json()["facts"]
                assert f2["txn.hour"] == 23
                assert f2["counterparty.first_seen_days"] == 0
                assert f2["counterparty.is_new"] is False

                # Across Dhaka midnight using UTC Z suffix: 18:15:00Z == 00:15:00+06:00 Dec 11
                r3 = await client.post(
                    "/decide",
                    json=_make_event(
                        "TRANSFER",
                        session_id="S-MIDNIGHT",
                        seq=3,
                        ts="2026-12-10T18:15:00Z",
                        first_seen="2026-12-10",
                    ),
                )
                f3 = r3.json()["facts"]
                assert f3["txn.hour"] == 0
                assert f3["counterparty.first_seen_days"] == 1
                assert f3["counterparty.is_new"] is False

                # Null first_seen at midnight rollover
                r4 = await client.post(
                    "/decide",
                    json=_make_event(
                        "TRANSFER",
                        session_id="S-MIDNIGHT",
                        seq=4,
                        ts="2026-12-11T00:15:00+06:00",
                        first_seen=None,
                    ),
                )
                f4 = r4.json()["facts"]
                assert f4["txn.hour"] == 0
                assert f4["counterparty.first_seen_days"] is None
                assert f4["counterparty.is_new"] is True

        asyncio.run(_run())
    finally:
        app.state.engine.close()


def test_builtin_mins_since_beneficiary_add_multiple_payees_and_floor_rounding() -> None:
    """Multiple BENEFICIARY_ADDs pick most recent matching payee, isolate customers, and floor at 59s/60s/119s."""
    history = HistoryStore()
    t0 = _dt("2026-12-10T22:00:00+06:00")

    _append_hist(
        history,
        2,
        _make_event("BENEFICIARY_ADD", seq=2, ts=_iso(t0), cust_id="C-1", beneficiary_account_id="X-1"),
        decision="ACK",
    )
    _append_hist(
        history,
        3,
        _make_event("BENEFICIARY_ADD", seq=3, ts=_iso(t0 + timedelta(minutes=10)), cust_id="C-1", beneficiary_account_id="X-2"),
        decision="ACK",
    )
    _append_hist(
        history,
        4,
        _make_event("BENEFICIARY_ADD", seq=4, ts=_iso(t0 + timedelta(minutes=20)), cust_id="C-1", beneficiary_account_id="X-1"),
        decision="ACK",
    )
    # Different customer adding X-3 must not bleed into C-1
    _append_hist(
        history,
        5,
        _make_event("BENEFICIARY_ADD", seq=5, ts=_iso(t0 + timedelta(minutes=20)), cust_id="C-2", beneficiary_account_id="X-3"),
        decision="ACK",
    )

    base = t0 + timedelta(minutes=20)
    ev_59s = _make_event("TRANSFER", ts=_iso(base + timedelta(seconds=59)), cust_id="C-1", cp_account_id="X-1")
    ev_60s = _make_event("TRANSFER", ts=_iso(base + timedelta(seconds=60)), cust_id="C-1", cp_account_id="X-1")
    ev_119s = _make_event("TRANSFER", ts=_iso(base + timedelta(seconds=119)), cust_id="C-1", cp_account_id="X-1")
    ev_other_payee = _make_event("TRANSFER", ts=_iso(base + timedelta(seconds=59)), cust_id="C-1", cp_account_id="X-2")
    ev_never_added = _make_event("TRANSFER", ts=_iso(base + timedelta(seconds=60)), cust_id="C-1", cp_account_id="X-3")

    assert compute_builtin_fact("counterparty.mins_since_beneficiary_add", ev_59s, base + timedelta(seconds=59), 10000, history, set()) == 0
    assert compute_builtin_fact("counterparty.mins_since_beneficiary_add", ev_60s, base + timedelta(seconds=60), 10000, history, set()) == 1
    assert compute_builtin_fact("counterparty.mins_since_beneficiary_add", ev_119s, base + timedelta(seconds=119), 10000, history, set()) == 1
    assert compute_builtin_fact("counterparty.mins_since_beneficiary_add", ev_other_payee, base + timedelta(seconds=59), 10000, history, set()) == 10
    assert compute_builtin_fact("counterparty.mins_since_beneficiary_add", ev_never_added, base + timedelta(seconds=60), 10000, history, set()) is None


def test_builtin_geo_is_home_absent_null_empty_true_false() -> None:
    """txn.geo_is_home returns None when geo/home_geo absent or null, and strict equality when present."""
    history = HistoryStore()
    now = _dt("2026-12-10T22:15:00+06:00")

    card_absent = _make_event("CARD_TXN", home_geo="Dhaka")
    bill_absent = _make_event("BILL_PAY", home_geo="Dhaka")
    assert compute_builtin_fact("txn.geo_is_home", card_absent, now, 1000, history, set()) is None
    assert compute_builtin_fact("txn.geo_is_home", bill_absent, now, 1000, history, set()) is None

    card_with_home = {**card_absent, "geo": "Dhaka"}
    bill_with_away = {**bill_absent, "geo": "Chittagong"}
    card_with_null = {**card_absent, "geo": None}
    assert compute_builtin_fact("txn.geo_is_home", card_with_home, now, 1000, history, set()) is True
    assert compute_builtin_fact("txn.geo_is_home", bill_with_away, now, 1000, history, set()) is False
    assert compute_builtin_fact("txn.geo_is_home", card_with_null, now, 1000, history, set()) is None

    tr_empty_geo = _make_event("TRANSFER", geo="", home_geo="Dhaka")
    tr_both_empty = _make_event("TRANSFER", geo="", home_geo="")
    tr_missing_home = _make_event("TRANSFER", geo="Dhaka")
    tr_missing_home["customer"]["home_geo"] = None
    assert compute_builtin_fact("txn.geo_is_home", tr_empty_geo, now, 1000, history, set()) is False
    assert compute_builtin_fact("txn.geo_is_home", tr_both_empty, now, 1000, history, set()) is True
    assert compute_builtin_fact("txn.geo_is_home", tr_missing_home, now, 1000, history, set()) is None


# ---------------------------------------------------------------------------
# 2. Exact inclusive window boundaries across ALL 10 durations & all 49 features
# ---------------------------------------------------------------------------


def _build_window_duration_scenario(window_min: int) -> tuple[list[str], int]:
    """Return expected feature names for window_min and verify every feature at delta=W*60 vs W*60+1."""
    return sorted(
        name for name, spec in FEATURE_REGISTRY.items() if spec.window_min == window_min
    ), window_min * 60


@pytest.mark.parametrize(
    "window_min",
    [5, 10, 15, 20, 25, 30, 45, 60, 90, 120],
)
def test_window_exact_boundary_all_durations_and_all_39_windowed_features(window_min: int) -> None:
    """Every windowed feature includes delta == W*60s and excludes delta == W*60 + 1s (and delta == -1s)."""
    feat_names, w_secs = _build_window_duration_scenario(window_min)
    assert feat_names, f"No features registered for {window_min}m"

    now = _dt("2026-12-10T23:59:00+06:00")
    t_out = now - timedelta(seconds=w_secs + 1)
    t_in = now - timedelta(seconds=w_secs)
    t_future = now + timedelta(seconds=1)

    for fname in feat_names:
        spec = FEATURE_REGISTRY[fname]
        history = HistoryStore()
        seq = 2

        # Craft two events with distinct attribute values so we can tell t_in from t_out cleanly.
        for ts_ev, amt, dev, cid, agent, fail_flag, first_seen in [
            (t_out, 50, "D-OUT", "C-OUT", "AG-OUT", False, None),
            (t_in, 80, "D-IN", "C-IN", "AG-IN", False, None),
        ]:
            # Adjust predicate-specific attributes so both t_out and t_in satisfy spec.predicate!
            if fname == "f.dev_big_60m":
                amt = 10000 if ts_ev == t_in else 15000
            elif fname == "f.small_card_10m":
                amt = 90 if ts_ev == t_in else 80
            elif fname in ("f.cash_max_45m", "f.tr_max_60m", "f.card_max_30m", "f.card_max_120m"):
                # Make t_out LARGER than t_in so excluding t_out is proven by max == 80 (not 500)!
                amt = 500 if ts_ev == t_out else 80

            ev_type = sorted(spec.types)[0]
            # For cust_amt_60m, dev_people_60m, dev_big_60m, last_out_memo, pick TRANSFER so all fields exist naturally.
            if fname in ("f.cust_amt_60m", "f.dev_people_60m", "f.dev_big_60m", "f.last_out_memo"):
                ev_type = "TRANSFER"
            # For distinct sender features on counterparty, vary sender account_id between t_out and t_in.
            sender_acc = "A-OUT" if (ts_ev == t_out and spec.key == "counterparty.account_id") else (
                "A-IN" if spec.key == "counterparty.account_id" else "A-1"
            )
            ev = _make_event(
                ev_type,
                seq=seq,
                ts=_iso(ts_ev),
                account_id=sender_acc,
                cust_id=cid if spec.key != "customer.id" else "C-1",
                amount=amt,
                device_id=dev if spec.key != "device_id" else "D-1",
                card_id="CARD-1",
                agent_id=agent,
                cp_account_id="X-1",
                first_seen=first_seen,
                success=fail_flag,
            )
            _append_hist(history, seq, ev)
            seq += 1

        # Add a delta = -1s future event that must be skipped without halting loop.
        cur_ev_type = sorted(spec.types)[0]
        if fname in ("f.cust_amt_60m", "f.dev_people_60m", "f.dev_big_60m"):
            cur_ev_type = "TRANSFER"
        future_ev = _make_event(
            cur_ev_type,
            seq=seq,
            ts=_iso(t_future),
            account_id="A-FUT" if spec.key == "counterparty.account_id" else "A-1",
            cust_id="C-FUT" if spec.key != "customer.id" else "C-1",
            amount=99999 if fname != "f.small_card_10m" else 50,
            device_id="D-FUT" if spec.key != "device_id" else "D-1",
            card_id="CARD-1",
            agent_id="AG-FUT",
            cp_account_id="X-1",
            first_seen=None,
            success=False,
        )
        _append_hist(history, seq, future_ev)

        cur_payload = _make_event(
            cur_ev_type,
            seq=seq + 1,
            ts=_iso(now),
            account_id="A-CUR" if spec.key == "counterparty.account_id" else "A-1",
            cust_id="C-CUR" if spec.key != "customer.id" else "C-1",
            amount=40,
            device_id="D-CUR" if spec.key != "device_id" else "D-1",
            card_id="CARD-1",
            agent_id="AG-CUR",
            cp_account_id="X-1",
            first_seen=None,
            success=False,
        )
        val = compute_feature(fname, cur_payload, now, history)

        if spec.agg == "count":
            expected = 1
        elif spec.agg == "sum":
            expected = (80 + 40) if spec.include_current else 80
        elif spec.agg == "max":
            # t_out had 500 (excluded), t_in had 80 (included), current had 40 (<80)
            expected = 80
        elif spec.agg == "distinct":
            expected = 2 if spec.include_current else 1
        else:
            raise AssertionError(f"Unexpected agg {spec.agg} for {fname}")

        assert val == expected, f"{fname} at W={window_min}m returned {val!r}, expected {expected!r}"


@pytest.mark.parametrize(
    ("feature_name", "past_event_type", "success_flag"),
    [
        ("f.mins_since_device_change", "DEVICE_CHANGE", True),
        ("f.mins_since_fail", "LOGIN", False),
        ("f.mins_since_login", "LOGIN", True),
        ("f.mins_since_out", "BILL_PAY", True),
        ("f.mins_since_reset", "PASSWORD_RESET", True),
        ("f.mins_since_sim_swap", "SIM_SWAP", True),
    ],
)
def test_mins_since_features_floor_rounding_and_predicate_isolation(
    feature_name: str, past_event_type: str, success_flag: bool
) -> None:
    """All 6 mins_since features floor-divide seconds by 60 (59s->0, 60s->1, 119s->1) and respect predicates."""
    history = HistoryStore()
    t0 = _dt("2026-12-10T22:00:00+06:00")

    # Add non-matching noise (opposite login success, or non-outgoing SALARY_CREDIT) after t0
    _append_hist(
        history,
        2,
        _make_event(past_event_type, seq=2, ts=_iso(t0), success=success_flag),
    )
    if past_event_type == "LOGIN":
        _append_hist(
            history,
            3,
            _make_event("LOGIN", seq=3, ts=_iso(t0 + timedelta(seconds=30)), success=not success_flag),
        )
    elif past_event_type == "BILL_PAY":
        _append_hist(
            history,
            3,
            _make_event("SALARY_CREDIT", seq=3, ts=_iso(t0 + timedelta(seconds=30))),
        )

    cur = _make_event("TRANSFER", seq=4, ts=_iso(t0))
    assert compute_feature(feature_name, cur, t0 + timedelta(seconds=59), history) == 0
    assert compute_feature(feature_name, cur, t0 + timedelta(seconds=60), history) == 1
    assert compute_feature(feature_name, cur, t0 + timedelta(seconds=119), history) == 1

    # Different customer/account returns None
    other = _make_event("TRANSFER", seq=4, ts=_iso(t0), account_id="A-OTHER", cust_id="C-OTHER")
    assert compute_feature(feature_name, other, t0 + timedelta(seconds=60), history) is None


def test_all_49_keyword_table_features_exhaustively_covered() -> None:
    """Sanity check that the 39 windowed + 6 mins_since + 4 last features equal all 49 features."""
    windowed = {n for n, s in FEATURE_REGISTRY.items() if s.window_min is not None}
    mins_since = {n for n, s in FEATURE_REGISTRY.items() if s.agg == "mins_since"}
    last_feats = {n for n, s in FEATURE_REGISTRY.items() if s.agg == "last"}

    assert len(FEATURE_REGISTRY) == 49
    assert len(windowed) == 39
    assert len(mins_since) == 6
    assert last_feats == {"f.last_memo", "f.last_out_memo", "f.last_reset_method", "f.new_device"}
    assert windowed | mins_since | last_feats == set(FEATURE_REGISTRY.keys())


# ---------------------------------------------------------------------------
# 3. Current-event-included vs excluded peers & non-qualifying current event type
# ---------------------------------------------------------------------------


def test_include_current_out_sum_30m_inc_vs_out_sum_30m_and_non_outgoing_current() -> None:
    """f.out_sum_30m_inc includes current outgoing txn while f.out_sum_30m excludes it; non-outgoing does not add."""
    ruleset = _ruleset_referencing_facts(["f.out_sum_30m_inc", "f.out_sum_30m"])
    app = create_app(StaticTestCompiler(ruleset))
    try:
        async def _run() -> None:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://testserver"
            ) as client:
                await client.post("/decide", json=make_session_start("S-INC-OUT", gap_timeout_ms=60))
                r2 = await client.post(
                    "/decide",
                    json=_make_event("TRANSFER", session_id="S-INC-OUT", seq=2, ts="2026-12-10T22:01:00+06:00", amount=1000),
                )
                assert r2.json()["facts"] == {"f.out_sum_30m_inc": 1000, "f.out_sum_30m": 0}

                r3 = await client.post(
                    "/decide",
                    json=_make_event("BILL_PAY", session_id="S-INC-OUT", seq=3, ts="2026-12-10T22:10:00+06:00", amount=2500),
                )
                assert r3.json()["facts"] == {"f.out_sum_30m_inc": 3500, "f.out_sum_30m": 1000}

        asyncio.run(_run())
    finally:
        app.state.engine.close()

    # Direct check: current SALARY_CREDIT has account_id="A-1" and amount=99999 but is not outgoing.
    history = HistoryStore()
    t0 = _dt("2026-12-10T22:01:00+06:00")
    _append_hist(history, 2, _make_event("TRANSFER", seq=2, ts=_iso(t0), amount=1000))
    sal = _make_event("SALARY_CREDIT", seq=3, ts="2026-12-10T22:05:00+06:00", amount=99999)
    assert compute_feature("f.out_sum_30m_inc", sal, _dt("2026-12-10T22:05:00+06:00"), history) == 1000


def test_include_current_card_max_120m_vs_card_max_30m_and_non_card_current() -> None:
    """f.card_max_120m includes current CARD_TXN; f.card_max_30m excludes it; MFS_CASHOUT with card_id is ignored."""
    history = HistoryStore()
    now = _dt("2026-12-10T22:30:00+06:00")

    first_card = _make_event("CARD_TXN", seq=2, ts=_iso(now), amount=4000, card_id="CARD-1")
    # With empty history, include_current gives 4000 while non-include returns None.
    assert compute_feature("f.card_max_120m", first_card, now, history) == 4000
    assert compute_feature("f.card_max_30m", first_card, now, history) is None

    _append_hist(history, 2, _make_event("CARD_TXN", seq=2, ts="2026-12-10T22:10:00+06:00", amount=500, card_id="CARD-1"))
    second_card = _make_event("CARD_TXN", seq=3, ts=_iso(now), amount=4000, card_id="CARD-1")
    assert compute_feature("f.card_max_120m", second_card, now, history) == 4000
    assert compute_feature("f.card_max_30m", second_card, now, history) == 500

    # Non-qualifying event type carrying card_id & huge amount must not affect f.card_max_120m
    cashout_with_card = {
        **_make_event("MFS_CASHOUT", seq=4, ts=_iso(now), amount=99999),
        "card_id": "CARD-1",
    }
    assert compute_feature("f.card_max_120m", cashout_with_card, now, history) == 500


def test_include_current_agents_90m_on_cashout_vs_transfer() -> None:
    """f.agents_90m counts current MFS_CASHOUT agent_id, deduplicates repeats, and ignores TRANSFER even with agent_id."""
    history = HistoryStore()
    t0 = _dt("2026-12-10T22:00:00+06:00")
    t1 = _dt("2026-12-10T22:10:00+06:00")

    _append_hist(history, 2, _make_event("MFS_CASHOUT", seq=2, ts=_iso(t0), account_id="A-1", agent_id="AG-1"))

    cur_new_agent = _make_event("MFS_CASHOUT", seq=3, ts=_iso(t1), account_id="A-1", agent_id="AG-2")
    cur_same_agent = _make_event("MFS_CASHOUT", seq=3, ts=_iso(t1), account_id="A-1", agent_id="AG-1")
    cur_transfer = {
        **_make_event("TRANSFER", seq=3, ts=_iso(t1), account_id="A-1"),
        "agent_id": "AG-EXTRA",
    }

    assert compute_feature("f.agents_90m", cur_new_agent, t1, history) == 2
    assert compute_feature("f.agents_90m", cur_same_agent, t1, history) == 1
    assert compute_feature("f.agents_90m", cur_transfer, t1, history) == 1


def test_include_current_counterparty_senders_vs_payers_60m_and_non_transfer_current() -> None:
    """f.cp_senders_30m, f.senders_15m, f.senders_to_cp_60m include current TRANSFER; f.payers_60m excludes it."""
    history = HistoryStore()
    t0 = _dt("2026-12-10T22:00:00+06:00")
    t1 = _dt("2026-12-10T22:10:00+06:00")

    _append_hist(history, 2, _make_event("TRANSFER", seq=2, ts=_iso(t0), account_id="A-1", cp_account_id="X-1"))

    cur_diff_sender = _make_event("TRANSFER", seq=3, ts=_iso(t1), account_id="A-2", cp_account_id="X-1")
    assert compute_feature("f.senders_15m", cur_diff_sender, t1, history) == 2
    assert compute_feature("f.cp_senders_30m", cur_diff_sender, t1, history) == 2
    assert compute_feature("f.senders_to_cp_60m", cur_diff_sender, t1, history) == 2
    assert compute_feature("f.payers_60m", cur_diff_sender, t1, history) == 1

    cur_same_sender = _make_event("TRANSFER", seq=3, ts=_iso(t1), account_id="A-1", cp_account_id="X-1")
    assert compute_feature("f.senders_15m", cur_same_sender, t1, history) == 1
    assert compute_feature("f.cp_senders_30m", cur_same_sender, t1, history) == 1
    assert compute_feature("f.senders_to_cp_60m", cur_same_sender, t1, history) == 1
    assert compute_feature("f.payers_60m", cur_same_sender, t1, history) == 1

    # Non-TRANSFER with injected counterparty does not increment include_current counterparty features.
    cur_cashout = {
        **_make_event("MFS_CASHOUT", seq=3, ts=_iso(t1), account_id="A-9"),
        "counterparty": {"account_id": "X-1", "bank": "B", "name": "N", "first_seen": None},
    }
    assert compute_feature("f.cp_senders_30m", cur_cashout, t1, history) == 1
    assert compute_feature("f.senders_15m", cur_cashout, t1, history) == 1
    assert compute_feature("f.senders_to_cp_60m", cur_cashout, t1, history) == 1


def test_include_current_handles_missing_or_bool_agg_field_gracefully() -> None:
    """include_current skips None agent_id and boolean amount instead of crashing or coercing bool to int."""
    history = HistoryStore()
    now = _dt("2026-12-10T22:10:00+06:00")

    cashout_no_agent = _make_event("MFS_CASHOUT", ts=_iso(now))
    cashout_no_agent["agent_id"] = None
    assert compute_feature("f.agents_90m", cashout_no_agent, now, history) == 0

    card_bool_amt = _make_event("CARD_TXN", ts=_iso(now))
    card_bool_amt["amount"] = True
    assert compute_feature("f.card_max_120m", card_bool_amt, now, history) is None

    tr_bool_amt = _make_event("TRANSFER", ts=_iso(now))
    tr_bool_amt["amount"] = True
    assert compute_feature("f.out_sum_30m_inc", tr_bool_amt, now, history) == 0


# ---------------------------------------------------------------------------
# 4. Missing key returns None (NOT 0) per Rule Language §1.6 #3
# ---------------------------------------------------------------------------


def test_missing_key_card_features_on_transfer_return_none() -> None:
    """All 7 card_id-keyed features return None (not 0) on TRANSFER even with prior CARD_TXN history."""
    history = HistoryStore()
    t0 = _dt("2026-12-10T22:00:00+06:00")
    _append_hist(history, 2, _make_event("CARD_TXN", seq=2, ts=_iso(t0), amount=50, card_id="CARD-1"))

    tr = _make_event("TRANSFER", seq=3, ts="2026-12-10T22:02:00+06:00")
    card_feats = [
        "f.card_30m",
        "f.card_cnt_5m",
        "f.card_count_10m",
        "f.card_max_120m",
        "f.card_max_30m",
        "f.card_txn_15m",
        "f.small_card_10m",
    ]
    for fname in card_feats:
        assert compute_feature(fname, tr, _dt("2026-12-10T22:02:00+06:00"), history) is None


def test_missing_key_counterparty_features_on_card_and_bill_return_none() -> None:
    """Counterparty-keyed features return None (not 0) on CARD_TXN and BILL_PAY via full /decide pipeline."""
    cp_feats = ["f.cp_senders_30m", "f.payers_60m", "f.senders_15m", "f.senders_to_cp_60m"]
    ruleset = _ruleset_referencing_facts(cp_feats)
    app = create_app(StaticTestCompiler(ruleset))
    try:
        async def _run() -> None:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://testserver"
            ) as client:
                await client.post("/decide", json=make_session_start("S-MISS-CP", gap_timeout_ms=60))
                await client.post(
                    "/decide",
                    json=_make_event("TRANSFER", session_id="S-MISS-CP", seq=2, ts="2026-12-10T22:01:00+06:00"),
                )
                r_card = await client.post(
                    "/decide",
                    json=_make_event("CARD_TXN", session_id="S-MISS-CP", seq=3, ts="2026-12-10T22:02:00+06:00"),
                )
                r_bill = await client.post(
                    "/decide",
                    json=_make_event("BILL_PAY", session_id="S-MISS-CP", seq=4, ts="2026-12-10T22:03:00+06:00"),
                )
                for resp in (r_card, r_bill):
                    facts = resp.json()["facts"]
                    for fname in cp_feats:
                        assert facts[fname] is None

        asyncio.run(_run())
    finally:
        app.state.engine.close()


def test_missing_key_device_features_on_cashout_and_card_return_none() -> None:
    """device_id-keyed features return None (not 0) on MFS_CASHOUT and CARD_TXN."""
    history = HistoryStore()
    t0 = _dt("2026-12-10T22:00:00+06:00")
    _append_hist(history, 2, _make_event("TRANSFER", seq=2, ts=_iso(t0), amount=20000, device_id="D-1"))
    _append_hist(history, 3, _make_event("LOGIN", seq=3, ts=_iso(t0), device_id="D-1", success=False))

    dev_feats = ["f.dev_big_60m", "f.dev_fail_30m", "f.dev_people_60m"]
    for ev_type in ("MFS_CASHOUT", "CARD_TXN"):
        ev = _make_event(ev_type, seq=4, ts="2026-12-10T22:05:00+06:00")
        for fname in dev_feats:
            assert compute_feature(fname, ev, _dt("2026-12-10T22:05:00+06:00"), history) is None


def test_missing_key_account_features_on_login_and_null_key_rule_eval() -> None:
    """Missing key returns None so `eq 0` is False while `is_missing` is True."""
    history = HistoryStore()
    t0 = _dt("2026-12-10T22:00:00+06:00")
    _append_hist(history, 2, _make_event("TRANSFER", seq=2, ts=_iso(t0), account_id="A-1"))
    login = _make_event("LOGIN", seq=3, ts="2026-12-10T22:05:00+06:00")
    assert compute_feature("f.out_count_10m", login, _dt("2026-12-10T22:05:00+06:00"), history) is None

    # End-to-end rule check: card_cnt_5m eq 0 must NOT match on TRANSFER, while is_missing MUST match.
    ruleset = CompiledRuleset(
        version="R-MISS-ZERO",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=(
            CompiledRule(
                id="R-EQ-ZERO",
                priority=5,
                enabled=True,
                when={"fact": "f.card_cnt_5m", "op": "eq", "value": 0},
                then=RuleOutcome("DECLINE", "CARD_TESTING", freeze=False),
                stop=True,
            ),
            CompiledRule(
                id="R-IS-MISS",
                priority=10,
                enabled=True,
                when={"fact": "f.card_cnt_5m", "op": "is_missing"},
                then=RuleOutcome("HOLD", "NONE", freeze=False),
                stop=True,
            ),
        ),
    )
    app = create_app(StaticTestCompiler(ruleset))
    try:
        async def _run() -> None:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://testserver"
            ) as client:
                await client.post("/decide", json=make_session_start("S-MISS-RULE", gap_timeout_ms=60))
                r = await client.post(
                    "/decide",
                    json=_make_event("TRANSFER", session_id="S-MISS-RULE", seq=2, ts="2026-12-10T22:01:00+06:00"),
                )
                body = r.json()
                assert body["decision"] == "HOLD"
                assert body["matched_rules"] == ["R-IS-MISS"]
                assert body["facts"]["f.card_cnt_5m"] is None

        asyncio.run(_run())
    finally:
        app.state.engine.close()


# ---------------------------------------------------------------------------
# 5. last_* empty string vs null vs absent; cust_amt_60m; exact thresholds
# ---------------------------------------------------------------------------


def test_last_memo_empty_string_null_absent_and_latest_overwrite() -> None:
    """f.last_memo preserves '' (present empty string), returns None when latest is null/absent, ignores MFS_CASHOUT."""
    history = HistoryStore()
    now = _dt("2026-12-10T22:20:00+06:00")
    cur = _make_event("TRANSFER", seq=99, ts=_iso(now))

    assert compute_feature("f.last_memo", cur, now, history) is None

    _append_hist(history, 2, _make_event("TRANSFER", seq=2, ts="2026-12-10T22:01:00+06:00", memo="rent"))
    assert compute_feature("f.last_memo", cur, now, history) == "rent"

    # Empty string "" IS present and must NOT be treated as None.
    _append_hist(history, 3, _make_event("TRANSFER", seq=3, ts="2026-12-10T22:02:00+06:00", memo=""))
    assert compute_feature("f.last_memo", cur, now, history) == ""

    # MFS_CASHOUT with memo must not overwrite f.last_memo (TRANSFER-only).
    _append_hist(history, 4, _make_event("MFS_CASHOUT", seq=4, ts="2026-12-10T22:03:00+06:00", memo="cash"))
    assert compute_feature("f.last_memo", cur, now, history) == ""

    # Latest TRANSFER has memo=None -> must return None (must NOT fall back to seq=2 or seq=3).
    _append_hist(history, 5, _make_event("TRANSFER", seq=5, ts="2026-12-10T22:04:00+06:00", memo=None))
    assert compute_feature("f.last_memo", cur, now, history) is None

    # Restore non-empty, then latest TRANSFER has memo key completely absent -> None.
    _append_hist(history, 6, _make_event("TRANSFER", seq=6, ts="2026-12-10T22:05:00+06:00", memo="ok"))
    assert compute_feature("f.last_memo", cur, now, history) == "ok"
    _append_hist(history, 7, _make_event("TRANSFER", seq=7, ts="2026-12-10T22:06:00+06:00", include_memo=False))
    assert compute_feature("f.last_memo", cur, now, history) is None


def test_last_out_memo_across_transfer_and_cashout_latest_without_memo() -> None:
    """f.last_out_memo spans TRANSFER & MFS_CASHOUT, handles '' vs absent/null, ignores CARD_TXN."""
    history = HistoryStore()
    now = _dt("2026-12-10T22:20:00+06:00")
    cur = _make_event("CARD_TXN", seq=99, ts=_iso(now))

    _append_hist(history, 2, _make_event("TRANSFER", seq=2, ts="2026-12-10T22:01:00+06:00", memo="pay"))
    assert compute_feature("f.last_out_memo", cur, now, history) == "pay"

    _append_hist(history, 3, _make_event("MFS_CASHOUT", seq=3, ts="2026-12-10T22:02:00+06:00", memo=""))
    assert compute_feature("f.last_out_memo", cur, now, history) == ""

    # CARD_TXN with an extra memo field is ignored by f.last_out_memo
    _append_hist(history, 4, {**_make_event("CARD_TXN", seq=4, ts="2026-12-10T22:03:00+06:00"), "memo": "card"})
    assert compute_feature("f.last_out_memo", cur, now, history) == ""

    # Latest MFS_CASHOUT without memo makes f.last_out_memo None (no fallback)
    _append_hist(history, 5, _make_event("MFS_CASHOUT", seq=5, ts="2026-12-10T22:04:00+06:00", include_memo=False))
    assert compute_feature("f.last_out_memo", cur, now, history) is None


def test_last_reset_method_empty_string_null_absent() -> None:
    """f.last_reset_method distinguishes '' from null/absent and does not fall back past latest reset."""
    history = HistoryStore()
    now = _dt("2026-12-10T22:20:00+06:00")
    cur = _make_event("TRANSFER", seq=99, ts=_iso(now))

    _append_hist(history, 2, _make_event("PASSWORD_RESET", seq=2, ts="2026-12-10T22:01:00+06:00", method="EMAIL"))
    assert compute_feature("f.last_reset_method", cur, now, history) == "EMAIL"

    _append_hist(history, 3, _make_event("PASSWORD_RESET", seq=3, ts="2026-12-10T22:02:00+06:00", method=""))
    assert compute_feature("f.last_reset_method", cur, now, history) == ""

    ev_null = _make_event("PASSWORD_RESET", seq=4, ts="2026-12-10T22:03:00+06:00")
    ev_null["method"] = None
    _append_hist(history, 4, ev_null)
    assert compute_feature("f.last_reset_method", cur, now, history) is None

    _append_hist(history, 5, _make_event("PASSWORD_RESET", seq=5, ts="2026-12-10T22:04:00+06:00", method="SMS"))
    assert compute_feature("f.last_reset_method", cur, now, history) == "SMS"
    ev_absent = _make_event("PASSWORD_RESET", seq=6, ts="2026-12-10T22:05:00+06:00")
    ev_absent.pop("method")
    _append_hist(history, 6, ev_absent)
    assert compute_feature("f.last_reset_method", cur, now, history) is None


def test_new_device_empty_string_null_absent_and_latest_overwrite() -> None:
    """f.new_device preserves '' on latest DEVICE_CHANGE and returns None when latest is null/absent."""
    history = HistoryStore()
    now = _dt("2026-12-10T22:20:00+06:00")
    cur = _make_event("TRANSFER", seq=99, ts=_iso(now))

    _append_hist(history, 2, _make_event("DEVICE_CHANGE", seq=2, ts="2026-12-10T22:01:00+06:00", new_device_id="D-2"))
    assert compute_feature("f.new_device", cur, now, history) == "D-2"

    _append_hist(history, 3, _make_event("DEVICE_CHANGE", seq=3, ts="2026-12-10T22:02:00+06:00", new_device_id=""))
    assert compute_feature("f.new_device", cur, now, history) == ""

    ev_null = _make_event("DEVICE_CHANGE", seq=4, ts="2026-12-10T22:03:00+06:00")
    ev_null["new_device_id"] = None
    _append_hist(history, 4, ev_null)
    assert compute_feature("f.new_device", cur, now, history) is None

    _append_hist(history, 5, _make_event("DEVICE_CHANGE", seq=5, ts="2026-12-10T22:04:00+06:00", new_device_id="D-5"))
    ev_absent = _make_event("DEVICE_CHANGE", seq=6, ts="2026-12-10T22:05:00+06:00")
    ev_absent.pop("new_device_id")
    _append_hist(history, 6, ev_absent)
    assert compute_feature("f.new_device", cur, now, history) is None


def test_cust_amt_60m_skips_login_without_amount_and_non_int_amount() -> None:
    """f.cust_amt_60m safely skips LOGIN without amount, null amount, boolean amount, and non-matching types."""
    history = HistoryStore()
    now = _dt("2026-12-10T22:20:00+06:00")

    _append_hist(history, 2, _make_event("TRANSFER", seq=2, ts="2026-12-10T22:01:00+06:00", amount=1500))
    _append_hist(history, 3, _make_event("LOGIN", seq=3, ts="2026-12-10T22:02:00+06:00"))
    _append_hist(history, 4, {**_make_event("LOGIN", seq=4, ts="2026-12-10T22:03:00+06:00"), "amount": None})
    _append_hist(history, 5, {**_make_event("LOGIN", seq=5, ts="2026-12-10T22:04:00+06:00"), "amount": True})
    _append_hist(history, 6, _make_event("MFS_CASHOUT", seq=6, ts="2026-12-10T22:05:00+06:00", amount=9000))
    _append_hist(history, 7, _make_event("TRANSFER", seq=7, ts="2026-12-10T22:06:00+06:00", amount=2500))

    cur = _make_event("TRANSFER", seq=8, ts=_iso(now), amount=777)
    assert compute_feature("f.cust_amt_60m", cur, now, history) == 4000


def test_dev_big_60m_exact_boundary_9999_vs_10000() -> None:
    """f.dev_big_60m counts TRANSFER/MFS_CASHOUT with amount >= 10000 (9999 excluded, 10000 included)."""
    history = HistoryStore()
    now = _dt("2026-12-10T22:20:00+06:00")

    _append_hist(history, 2, _make_event("TRANSFER", seq=2, ts="2026-12-10T22:01:00+06:00", amount=9999, device_id="D-1"))
    _append_hist(history, 3, _make_event("TRANSFER", seq=3, ts="2026-12-10T22:02:00+06:00", amount=10000, device_id="D-1"))
    _append_hist(history, 4, {**_make_event("MFS_CASHOUT", seq=4, ts="2026-12-10T22:03:00+06:00", amount=9999), "device_id": "D-1"})
    _append_hist(history, 5, {**_make_event("MFS_CASHOUT", seq=5, ts="2026-12-10T22:04:00+06:00", amount=10000), "device_id": "D-1"})
    _append_hist(history, 6, _make_event("MFS_CASHOUT", seq=6, ts="2026-12-10T22:05:00+06:00", amount=50000))
    _append_hist(history, 7, {**_make_event("CARD_TXN", seq=7, ts="2026-12-10T22:05:30+06:00", amount=50000), "device_id": "D-1"})

    cur = _make_event("TRANSFER", seq=8, ts=_iso(now), amount=20000, device_id="D-1")
    assert compute_feature("f.dev_big_60m", cur, now, history) == 2


def test_small_card_10m_exact_boundary_100_vs_101() -> None:
    """f.small_card_10m counts CARD_TXN with amount <= 100 (100 included, 101 excluded)."""
    history = HistoryStore()
    now = _dt("2026-12-10T22:10:00+06:00")

    _append_hist(history, 2, _make_event("CARD_TXN", seq=2, ts="2026-12-10T22:01:00+06:00", amount=100, card_id="CARD-1"))
    _append_hist(history, 3, _make_event("CARD_TXN", seq=3, ts="2026-12-10T22:02:00+06:00", amount=101, card_id="CARD-1"))
    _append_hist(history, 4, _make_event("CARD_TXN", seq=4, ts="2026-12-10T22:03:00+06:00", amount=1, card_id="CARD-1"))
    _append_hist(history, 5, {**_make_event("TRANSFER", seq=5, ts="2026-12-10T22:04:00+06:00", amount=50), "card_id": "CARD-1"})

    cur = _make_event("CARD_TXN", seq=6, ts=_iso(now), amount=10, card_id="CARD-1")
    assert compute_feature("f.small_card_10m", cur, now, history) == 2


# ---------------------------------------------------------------------------
# 6. History visibility: RULES_UPDATE, declined/frozen/insufficient/hold,
#    dropped/invalid/duplicate exclusion, multi-entity isolation, type separation
# ---------------------------------------------------------------------------


def test_history_before_rules_update_visible_to_new_rules() -> None:
    """Events recorded before RULES_UPDATE are visible to newly installed rules referencing new features."""
    initial = CompiledRuleset(
        version="R-1",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=(),
    )
    updated = CompiledRuleset(
        version="R-2",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=(
            CompiledRule(
                id="R-AFTER-UPDATE",
                priority=1,
                enabled=True,
                when={
                    "all": [
                        {"fact": "f.out_count_10m", "op": "gte", "value": 2},
                        {"fact": "f.failed_logins_20m", "op": "gte", "value": 1},
                        {"fact": "counterparty.mins_since_beneficiary_add", "op": "lte", "value": 10},
                    ]
                },
                then=RuleOutcome("DECLINE", "ACCOUNT_TAKEOVER", freeze=False),
                stop=True,
            ),
        ),
    )
    app = create_app(StaticTestCompiler(initial, updates=[updated]))
    try:
        async def _run() -> None:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://testserver"
            ) as client:
                await client.post("/decide", json=make_session_start("S-RUPD", gap_timeout_ms=60))
                await client.post("/decide", json=_make_event("LOGIN", session_id="S-RUPD", seq=2, ts="2026-12-10T22:00:00+06:00", success=False))
                await client.post("/decide", json=_make_event("BENEFICIARY_ADD", session_id="S-RUPD", seq=3, ts="2026-12-10T22:01:00+06:00", beneficiary_account_id="X-1"))
                await client.post("/decide", json=_make_event("MFS_CASHOUT", session_id="S-RUPD", seq=4, ts="2026-12-10T22:02:00+06:00", amount=500))
                await client.post("/decide", json=_make_event("TRANSFER", session_id="S-RUPD", seq=5, ts="2026-12-10T22:03:00+06:00", amount=600))

                upd = await client.post(
                    "/decide",
                    json={
                        "session_id": "S-RUPD",
                        "seq": 6,
                        "type": "RULES_UPDATE",
                        "ts": "2026-12-10T22:04:00+06:00",
                        "received_at": "2026-12-10T22:04:00+06:00",
                        "rules": {"version": "R-2", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []},
                    },
                )
                assert upd.status_code == 200
                assert upd.json()["decision"] == "ACK"

                r7 = await client.post(
                    "/decide",
                    json=_make_event("TRANSFER", session_id="S-RUPD", seq=7, ts="2026-12-10T22:05:00+06:00", amount=700, cp_account_id="X-1"),
                )
                body = r7.json()
                assert body["decision"] == "DECLINE"
                assert body["matched_rules"] == ["R-AFTER-UPDATE"]
                assert body["facts"]["f.out_count_10m"] == 2
                assert body["facts"]["f.failed_logins_20m"] == 1
                assert body["facts"]["counterparty.mins_since_beneficiary_add"] == 4

        asyncio.run(_run())
    finally:
        app.state.engine.close()


def test_history_counts_decline_account_frozen_insufficient_funds_and_hold() -> None:
    """DECLINE, ACCOUNT_FROZEN, INSUFFICIENT_FUNDS, and HOLD events all enter HistoryStore and count in features."""
    ruleset = CompiledRuleset(
        version="R-HIST-DEC",
        default_decision="APPROVE",
        default_reason="NONE",
        rules=(
            CompiledRule(
                id="R-DEC-FREEZE",
                priority=1,
                enabled=True,
                when={"fact": "event.amount", "op": "eq", "value": 1000},
                then=RuleOutcome("DECLINE", "ACCOUNT_TAKEOVER", freeze=True),
                stop=True,
            ),
            CompiledRule(
                id="R-HOLD",
                priority=2,
                enabled=True,
                when={"fact": "event.amount", "op": "eq", "value": 2000},
                then=RuleOutcome("HOLD", "MULE_ACTIVITY", freeze=False),
                stop=True,
            ),
            CompiledRule(
                id="R-OBS",
                priority=99,
                enabled=True,
                when={"any": [{"fact": f, "op": "is_missing"} for f in ["f.out_count_10m", "f.out_sum_30m", "f.dev_big_60m", "f.payers_60m"]]},
                then=RuleOutcome("APPROVE", "NONE", freeze=False),
                stop=False,
            ),
        ),
    )
    app = create_app(StaticTestCompiler(ruleset))
    try:
        async def _run() -> None:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://testserver"
            ) as client:
                await client.post(
                    "/decide",
                    json=make_session_start(
                        "S-DEC-HIST",
                        accounts=[
                            {"account_id": "A-1", "customer_id": "C-1", "balance": 50000},
                            {"account_id": "A-2", "customer_id": "C-2", "balance": 500},
                        ],
                        gap_timeout_ms=60,
                    ),
                )
                # seq=2: rule DECLINE + freeze on A-1 (amount=1000)
                r2 = await client.post("/decide", json=_make_event("TRANSFER", session_id="S-DEC-HIST", seq=2, ts="2026-12-10T22:01:00+06:00", account_id="A-1", amount=1000, device_id="D-SHARED", cp_account_id="X-SHARED"))
                assert r2.json()["decision"] == "DECLINE"

                # seq=3: ACCOUNT_FROZEN on A-1 (amount=12000)
                r3 = await client.post("/decide", json=_make_event("TRANSFER", session_id="S-DEC-HIST", seq=3, ts="2026-12-10T22:02:00+06:00", account_id="A-1", amount=12000, device_id="D-SHARED", cp_account_id="X-SHARED"))
                assert r3.json()["reason_codes"] == ["ACCOUNT_FROZEN"]

                # seq=4: INSUFFICIENT_FUNDS on A-2 (balance=500, amount=15000)
                r4 = await client.post("/decide", json=_make_event("TRANSFER", session_id="S-DEC-HIST", seq=4, ts="2026-12-10T22:03:00+06:00", account_id="A-2", cust_id="C-2", amount=15000, device_id="D-SHARED", cp_account_id="X-SHARED"))
                assert r4.json()["reason_codes"] == ["INSUFFICIENT_FUNDS"]

                # seq=5: HOLD on A-2? No, A-2 has 500 balance; give A-2 salary credit first so HOLD succeeds, or use A-3?
                # Credit A-2 10000 so seq=6 gets HOLD (amount=2000)
                await client.post("/decide", json=_make_event("SALARY_CREDIT", session_id="S-DEC-HIST", seq=5, ts="2026-12-10T22:04:00+06:00", account_id="A-2", cust_id="C-2", amount=10000))
                r6 = await client.post("/decide", json=_make_event("TRANSFER", session_id="S-DEC-HIST", seq=6, ts="2026-12-10T22:05:00+06:00", account_id="A-2", cust_id="C-2", amount=2000, device_id="D-SHARED", cp_account_id="X-SHARED"))
                assert r6.json()["decision"] == "HOLD"

                # seq=7: APPROVE on A-2 sees A-2's INSUFFICIENT_FUNDS (seq=4) + HOLD (seq=6),
                # and shared device D-SHARED sees seq=3 (12000, ACCOUNT_FROZEN) + seq=4 (15000, INSUFFICIENT_FUNDS),
                # and shared payee X-SHARED sees both A-1 and A-2 (2 payers)!
                r7 = await client.post("/decide", json=_make_event("TRANSFER", session_id="S-DEC-HIST", seq=7, ts="2026-12-10T22:06:00+06:00", account_id="A-2", cust_id="C-2", amount=300, device_id="D-SHARED", cp_account_id="X-SHARED"))
                facts = r7.json()["facts"]
                assert facts["f.out_count_10m"] == 2
                assert facts["f.out_sum_30m"] == 17000
                assert facts["f.dev_big_60m"] == 2
                assert facts["f.payers_60m"] == 2

        asyncio.run(_run())
    finally:
        app.state.engine.close()


def test_history_excludes_dropped_gap_timeout_events() -> None:
    """Events dropped by gap timeout (later returning 409 STALE_SEQ) never enter HistoryStore."""
    ruleset = _ruleset_referencing_facts(["f.out_count_10m", "f.out_sum_30m"])
    app = create_app(StaticTestCompiler(ruleset))
    try:
        async def _run() -> None:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://testserver"
            ) as client:
                await client.post("/decide", json=make_session_start("S-GAP", gap_timeout_ms=60))
                # Skip seq=2, send seq=3 -> waits gap_timeout_ms then processes seq=3
                r3 = await client.post(
                    "/decide",
                    json=_make_event("TRANSFER", session_id="S-GAP", seq=3, ts="2026-12-10T22:02:00+06:00", amount=5000),
                )
                assert r3.status_code == 200
                assert r3.json()["facts"] == {"f.out_count_10m": 0, "f.out_sum_30m": 0}

                # Late seq=2 arrives -> 409 STALE_SEQ
                r2 = await client.post(
                    "/decide",
                    json=_make_event("TRANSFER", session_id="S-GAP", seq=2, ts="2026-12-10T22:01:00+06:00", amount=9000),
                )
                assert r2.status_code == 409
                assert r2.json()["error"] == "STALE_SEQ"

                # seq=4 sees only seq=3 (5000), NOT dropped seq=2 (9000)
                r4 = await client.post(
                    "/decide",
                    json=_make_event("TRANSFER", session_id="S-GAP", seq=4, ts="2026-12-10T22:03:00+06:00", amount=100),
                )
                assert r4.json()["facts"] == {"f.out_count_10m": 1, "f.out_sum_30m": 5000}

        asyncio.run(_run())
    finally:
        app.state.engine.close()


def test_history_excludes_invalid_400_and_422_events() -> None:
    """HTTP 400 validation errors and HTTP 422 RULES_UPDATE errors never enter HistoryStore."""
    from night_watch.rule_compiler import CompilationError

    ruleset = _ruleset_referencing_facts(["f.out_count_10m", "f.out_sum_30m"])
    app = create_app(StaticTestCompiler(ruleset, updates=[CompilationError("bad")]))
    try:
        async def _run() -> None:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://testserver"
            ) as client:
                await client.post("/decide", json=make_session_start("S-INV", gap_timeout_ms=60))

                bad_amt = _make_event("TRANSFER", session_id="S-INV", seq=2, ts="2026-12-10T22:01:00+06:00", amount=-50)
                bad_acc = _make_event("TRANSFER", session_id="S-INV", seq=2, ts="2026-12-10T22:01:00+06:00", account_id="A-NOPE", amount=1000)
                bad_type = {"session_id": "S-INV", "seq": 2, "type": "NO_SUCH_TYPE", "ts": "2026-12-10T22:01:00+06:00", "received_at": "2026-12-10T22:01:00+06:00"}
                for bad in (bad_amt, bad_acc, bad_type):
                    resp = await client.post("/decide", json=bad)
                    assert resp.status_code == 400

                bad_upd = {
                    "session_id": "S-INV",
                    "seq": 2,
                    "type": "RULES_UPDATE",
                    "ts": "2026-12-10T22:01:00+06:00",
                    "received_at": "2026-12-10T22:01:00+06:00",
                    "rules": {"version": "R-BAD"},
                }
                # 422 RULES_UPDATE consumes seq=2 per Rule Language §1.8, without writing HistoryStore.
                r_upd = await client.post("/decide", json=bad_upd)
                assert r_upd.status_code == 422

                # seq=3 sees completely empty history (neither 400s nor failed 422 RULES_UPDATE entered HistoryStore).
                r_ok = await client.post(
                    "/decide",
                    json=_make_event("TRANSFER", session_id="S-INV", seq=3, ts="2026-12-10T22:02:00+06:00", amount=400),
                )
                assert r_ok.status_code == 200
                assert r_ok.json()["facts"] == {"f.out_count_10m": 0, "f.out_sum_30m": 0}

        asyncio.run(_run())
    finally:
        app.state.engine.close()


def test_history_excludes_duplicate_idempotent_replays_and_conflicts() -> None:
    """Duplicate replays return cached 200 and SEQ_CONFLICT returns 409 without duplicating HistoryStore entries."""
    ruleset = _ruleset_referencing_facts(["f.out_count_10m", "f.out_sum_30m", "f.payers_60m"])
    app = create_app(StaticTestCompiler(ruleset))
    try:
        async def _run() -> None:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://testserver"
            ) as client:
                await client.post("/decide", json=make_session_start("S-DUP", gap_timeout_ms=60))
                ev2 = _make_event("TRANSFER", session_id="S-DUP", seq=2, ts="2026-12-10T22:01:00+06:00", amount=2000)
                first = await client.post("/decide", json=ev2)
                assert first.status_code == 200

                for _ in range(3):
                    dup = await client.post("/decide", json=ev2)
                    assert dup.status_code == 200
                    assert dup.json() == first.json()

                conflict = await client.post(
                    "/decide",
                    json=_make_event("TRANSFER", session_id="S-DUP", seq=2, ts="2026-12-10T22:01:00+06:00", amount=2001),
                )
                assert conflict.status_code == 409
                assert conflict.json()["error"] == "PAYLOAD_MISMATCH"

                r3 = await client.post(
                    "/decide",
                    json=_make_event("TRANSFER", session_id="S-DUP", seq=3, ts="2026-12-10T22:02:00+06:00", amount=500),
                )
                assert r3.json()["facts"] == {
                    "f.out_count_10m": 1,
                    "f.out_sum_30m": 2000,
                    "f.payers_60m": 1,
                }

        asyncio.run(_run())
    finally:
        app.state.engine.close()


def test_multi_entity_key_isolation_within_same_session() -> None:
    """Within one session, account_id, customer.id, card_id, device_id, and counterparty.account_id stay isolated."""
    all_keys_facts = [
        "f.out_count_10m",
        "f.out_sum_30m",
        "f.cust_amt_60m",
        "f.cash_count_60m",
        "f.card_count_10m",
        "f.dev_big_60m",
        "f.payers_60m",
    ]
    ruleset = _ruleset_referencing_facts(all_keys_facts)
    app = create_app(StaticTestCompiler(ruleset))
    try:
        async def _run() -> None:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://testserver"
            ) as client:
                await client.post(
                    "/decide",
                    json=make_session_start(
                        "S-MULTI",
                        accounts=[
                            {"account_id": "A-1A", "customer_id": "C-1", "balance": 100000},
                            {"account_id": "A-1B", "customer_id": "C-1", "balance": 100000},
                            {"account_id": "A-2", "customer_id": "C-2", "balance": 100000},
                        ],
                        gap_timeout_ms=60,
                    ),
                )
                # C-1 on account A-1A, device D-1, payee X-1
                await client.post("/decide", json=_make_event("TRANSFER", session_id="S-MULTI", seq=2, ts="2026-12-10T22:01:00+06:00", account_id="A-1A", cust_id="C-1", amount=15000, device_id="D-1", cp_account_id="X-1"))
                # C-1 on second account A-1B, device D-2, payee X-2
                await client.post("/decide", json=_make_event("TRANSFER", session_id="S-MULTI", seq=3, ts="2026-12-10T22:02:00+06:00", account_id="A-1B", cust_id="C-1", amount=12000, device_id="D-2", cp_account_id="X-2"))
                # C-1 cashout on A-1B, CARD_TXN on CARD-OTHER
                await client.post("/decide", json=_make_event("MFS_CASHOUT", session_id="S-MULTI", seq=4, ts="2026-12-10T22:03:00+06:00", account_id="A-1B", cust_id="C-1", amount=1000))
                await client.post("/decide", json=_make_event("CARD_TXN", session_id="S-MULTI", seq=5, ts="2026-12-10T22:04:00+06:00", account_id="A-1A", cust_id="C-1", amount=300, card_id="CARD-OTHER"))
                # C-2 on A-2, D-2, X-2
                await client.post("/decide", json=_make_event("TRANSFER", session_id="S-MULTI", seq=6, ts="2026-12-10T22:05:00+06:00", account_id="A-2", cust_id="C-2", amount=20000, device_id="D-2", cp_account_id="X-2"))

                # Probe A-1A (C-1) on D-1, X-1 -> only A-1A's outgoings (seq=2, seq=5), C-1's cust_amt (15000+12000), C-1's cash_count (1), D-1's big (1), X-1's payers (1)
                r_probe = await client.post("/decide", json=_make_event("TRANSFER", session_id="S-MULTI", seq=7, ts="2026-12-10T22:06:00+06:00", account_id="A-1A", cust_id="C-1", amount=500, device_id="D-1", cp_account_id="X-1"))
                f = r_probe.json()["facts"]
                assert f["f.out_count_10m"] == 2
                assert f["f.out_sum_30m"] == 15300
                assert f["f.cust_amt_60m"] == 27000
                assert f["f.cash_count_60m"] == 1
                assert f["f.card_count_10m"] is None
                assert f["f.dev_big_60m"] == 1
                assert f["f.payers_60m"] == 1

                # Probe CARD-1 on A-2 (C-2) -> CARD-OTHER must not leak into CARD-1
                r_card = await client.post("/decide", json=_make_event("CARD_TXN", session_id="S-MULTI", seq=8, ts="2026-12-10T22:07:00+06:00", account_id="A-2", cust_id="C-2", amount=100, card_id="CARD-1"))
                assert r_card.json()["facts"]["f.card_count_10m"] == 0

        asyncio.run(_run())
    finally:
        app.state.engine.close()


def test_distinct_count_and_index_key_type_separation() -> None:
    """_typed_key keeps 1 (int), True (bool), and '1' (str) separate in both distinct counts and index lookup."""
    history = HistoryStore()
    now = _dt("2026-12-10T22:10:00+06:00")

    for seq, dev_val in enumerate((1, True, "1"), start=2):
        ev = _make_event("LOGIN", seq=seq, ts="2026-12-10T22:01:00+06:00", cust_id="C-1")
        ev["device_id"] = dev_val
        _append_hist(history, seq, ev)

    cur_login = _make_event("LOGIN", seq=5, ts=_iso(now), cust_id="C-1")
    assert compute_feature("f.devices_60m", cur_login, now, history) == 3

    # Also verify HistoryStore index keys isolate 1 vs True vs "1"
    for seq, acc_val in enumerate((1, True, "1"), start=10):
        ev = _make_event("TRANSFER", seq=seq, ts="2026-12-10T22:02:00+06:00", amount=100)
        ev["account_id"] = acc_val
        _append_hist(history, seq, ev)

    assert len(history.get_indexed("account_id", 1)) == 1
    assert len(history.get_indexed("account_id", True)) == 1
    assert len(history.get_indexed("account_id", "1")) == 1
