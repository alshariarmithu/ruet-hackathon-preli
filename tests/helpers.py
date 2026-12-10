"""Shared helpers and test compilers for the Night Watch test suite."""

from __future__ import annotations

from typing import Any

from night_watch.models import CompiledRuleset
from night_watch.rule_compiler import RuleCompiler


class StaticTestCompiler(RuleCompiler):
    """Test compiler that returns predetermined initial/updated CompiledRulesets."""

    def __init__(
        self,
        initial: CompiledRuleset | Exception,
        updates: list[CompiledRuleset | Exception] | None = None,
    ) -> None:
        self._initial = initial
        self._updates = list(updates or [])

    async def compile_initial_ruleset(
        self, raw_ruleset: dict[str, Any]
    ) -> CompiledRuleset:
        if isinstance(self._initial, Exception):
            raise self._initial
        return self._initial

    async def compile_ruleset_update(
        self,
        raw_ruleset: dict[str, Any],
        current_ruleset: CompiledRuleset,
    ) -> CompiledRuleset:
        if not self._updates:
            return current_ruleset
        nxt = self._updates.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def make_customer(
    cust_id: str = "C-1",
    *,
    segment: str = "SALARIED",
    age_band: str = "26-35",
    account_age_days: int = 365,
    last_active_days: int = 1,
    avg_monthly_out: int = 30000,
    home_geo: str = "Dhaka",
) -> dict[str, Any]:
    return {
        "id": cust_id,
        "segment": segment,
        "age_band": age_band,
        "account_age_days": account_age_days,
        "last_active_days": last_active_days,
        "avg_monthly_out": avg_monthly_out,
        "home_geo": home_geo,
    }


def make_session_start(
    session_id: str = "S-1",
    *,
    accounts: list[dict[str, Any]] | None = None,
    hold_capacity_per_hour: int = 5,
    gap_timeout_ms: int = 150,
    ts: str = "2026-12-10T22:00:00+06:00",
    default_decision: str = "APPROVE",
    default_reason: str = "NONE",
) -> dict[str, Any]:
    if accounts is None:
        accounts = [
            {"account_id": "A-1", "customer_id": "C-1", "balance": 100000},
            {"account_id": "A-2", "customer_id": "C-2", "balance": 50000},
        ]
    return {
        "session_id": session_id,
        "seq": 1,
        "type": "SESSION_START",
        "ts": ts,
        "received_at": ts,
        "config": {
            "night_start": "2026-12-10T22:00:00+06:00",
            "night_end": "2026-12-11T04:00:00+06:00",
            "hold_capacity_per_hour": hold_capacity_per_hour,
            "gap_timeout_ms": gap_timeout_ms,
            "accounts": accounts,
            "rules": {
                "version": "R-1",
                "default": {
                    "decision": default_decision,
                    "reason": default_reason,
                },
                "rules": [],
            },
        },
    }


def make_transfer(
    session_id: str,
    seq: int,
    ts: str,
    *,
    account_id: str = "A-1",
    customer: dict[str, Any] | None = None,
    amount: int = 1000,
    rail: str = "NPSB",
    device_id: str = "D-1",
    geo: str = "Dhaka",
    cp_account_id: str = "X-1",
    cp_bank: str = "Other Bank",
    cp_name: str = "Payee",
    first_seen: str | None = None,
    memo: str | None = "test",
) -> dict[str, Any]:
    ev: dict[str, Any] = {
        "session_id": session_id,
        "seq": seq,
        "type": "TRANSFER",
        "ts": ts,
        "received_at": ts,
        "customer": customer or make_customer("C-1"),
        "account_id": account_id,
        "amount": amount,
        "rail": rail,
        "device_id": device_id,
        "geo": geo,
        "counterparty": {
            "account_id": cp_account_id,
            "bank": cp_bank,
            "name": cp_name,
            "first_seen": first_seen,
        },
    }
    if memo is not None:
        ev["memo"] = memo
    return ev
