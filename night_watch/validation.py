"""Strict request parsing and schema validation for Night Watch (Problem Statement §7, §8.4)."""

from __future__ import annotations

import json
import re
from datetime import date, datetime
from typing import Any

from .models import (
    AGE_BANDS,
    DHAKA_TZ,
    ENTRY_MODES,
    EVENT_TYPES,
    MONEY_TYPES,
    RAILS,
    SEGMENTS,
    VERDICTS,
)

_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:Z|[+-]\d{2}:\d{2})$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ValidationError(Exception):
    """Raised when an incoming request fails HTTP 400 validation."""

    def __init__(self, code: str, status: int = 400) -> None:
        super().__init__(code)
        self.code = code
        self.status = status


def _reject_constant(val: str) -> Any:
    raise ValueError(f"Non-standard JSON constant: {val}")


def parse_json_object(raw_body: bytes) -> dict[str, Any]:
    """Parse raw HTTP body into a JSON object, or raise MALFORMED_JSON."""
    try:
        text = raw_body.decode("utf-8")
        data = json.loads(text, parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValidationError("MALFORMED_JSON") from exc
    if not isinstance(data, dict):
        raise ValidationError("MALFORMED_JSON")
    return data


def canonicalize_payload(payload: dict[str, Any]) -> str:
    """Produce a deterministic canonical string for exact payload equality.

    Excludes `received_at` (Problem Statement §7.2: receipt time is not used by any
    rule or pipeline step, so duplicate deliveries may carry a later `received_at`).
    JSON serialization naturally preserves type distinctions such as 1 vs true
    and ignores object key order.
    """
    normalized = {k: v for k, v in payload.items() if k != "received_at"}
    return json.dumps(
        normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def parse_timestamp(val: Any) -> datetime:
    """Validate and parse an ISO-8601 whole-second timestamp into Dhaka timezone."""
    if not isinstance(val, str) or not _TS_RE.match(val):
        raise ValidationError("INVALID_FIELD")
    try:
        dt = datetime.fromisoformat(val)
    except ValueError as exc:
        raise ValidationError("INVALID_FIELD") from exc
    if dt.tzinfo is None:
        raise ValidationError("INVALID_FIELD")
    return dt.astimezone(DHAKA_TZ)


def _validate_date_str(val: Any) -> date:
    if not isinstance(val, str) or not _DATE_RE.match(val):
        raise ValidationError("INVALID_FIELD")
    try:
        return date.fromisoformat(val)
    except ValueError as exc:
        raise ValidationError("INVALID_FIELD") from exc


def _require(obj: dict[str, Any], key: str) -> Any:
    if key not in obj or obj[key] is None:
        raise ValidationError("MISSING_FIELD")
    return obj[key]


def _require_str(obj: dict[str, Any], key: str) -> str:
    val = _require(obj, key)
    if not isinstance(val, str):
        raise ValidationError("INVALID_FIELD")
    return val


def _require_non_empty_str(obj: dict[str, Any], key: str) -> str:
    val = _require_str(obj, key)
    if not val:
        raise ValidationError("INVALID_FIELD")
    return val


def _require_int(obj: dict[str, Any], key: str, *, min_val: int | None = None) -> int:
    val = _require(obj, key)
    if not _is_strict_int(val):
        raise ValidationError("INVALID_FIELD")
    if min_val is not None and val < min_val:
        raise ValidationError("INVALID_FIELD")
    return val


def _require_bool(obj: dict[str, Any], key: str) -> bool:
    val = _require(obj, key)
    if not isinstance(val, bool):
        raise ValidationError("INVALID_FIELD")
    return val


def _require_enum(obj: dict[str, Any], key: str, allowed: frozenset[str]) -> str:
    val = _require(obj, key)
    if not isinstance(val, str) or val not in allowed:
        raise ValidationError("INVALID_FIELD")
    return val


def _require_dict(obj: dict[str, Any], key: str) -> dict[str, Any]:
    val = _require(obj, key)
    if not isinstance(val, dict):
        raise ValidationError("INVALID_FIELD")
    return val


def _validate_optional_memo(obj: dict[str, Any]) -> None:
    if "memo" in obj and obj["memo"] is not None:
        if not isinstance(obj["memo"], str):
            raise ValidationError("INVALID_FIELD")


def _validate_customer(obj: dict[str, Any]) -> None:
    cust = _require_dict(obj, "customer")
    _require_non_empty_str(cust, "id")
    _require_enum(cust, "segment", SEGMENTS)
    _require_enum(cust, "age_band", AGE_BANDS)
    _require_int(cust, "account_age_days", min_val=0)
    _require_int(cust, "last_active_days", min_val=0)
    _require_int(cust, "avg_monthly_out", min_val=0)
    _require_str(cust, "home_geo")


def _validate_counterparty(obj: dict[str, Any]) -> dict[str, Any]:
    cp = _require_dict(obj, "counterparty")
    _require_non_empty_str(cp, "account_id")
    _require_str(cp, "bank")
    _require_str(cp, "name")
    # Section 7.6: first_seen may be null, but the key itself is required.
    if "first_seen" not in cp:
        raise ValidationError("MISSING_FIELD")
    if cp["first_seen"] is not None:
        _validate_date_str(cp["first_seen"])
    return cp


def _validate_beneficiary(obj: dict[str, Any]) -> None:
    ben = _require_dict(obj, "beneficiary")
    _require_non_empty_str(ben, "account_id")
    _require_str(ben, "bank")
    _require_str(ben, "name")


def _validate_merchant(obj: dict[str, Any]) -> None:
    merch = _require_dict(obj, "merchant")
    _require_non_empty_str(merch, "id")
    _require_str(merch, "category")
    _require_str(merch, "country")


def _validate_session_config(obj: dict[str, Any]) -> None:
    cfg = _require_dict(obj, "config")
    parse_timestamp(_require(cfg, "night_start"))
    parse_timestamp(_require(cfg, "night_end"))
    _require_int(cfg, "hold_capacity_per_hour", min_val=0)
    _require_int(cfg, "gap_timeout_ms", min_val=0)

    accounts = _require(cfg, "accounts")
    if not isinstance(accounts, list):
        raise ValidationError("INVALID_FIELD")
    for acc in accounts:
        if not isinstance(acc, dict):
            raise ValidationError("INVALID_FIELD")
        _require_non_empty_str(acc, "account_id")
        _require_non_empty_str(acc, "customer_id")
        _require_int(acc, "balance", min_val=0)

    # Rule Language §1.1: rulesets from grader are always well-formed; ensure present object.
    _require_dict(cfg, "rules")


def validate_envelope(payload: dict[str, Any]) -> tuple[str, int, str, datetime]:
    """Validate common envelope fields and return (session_id, seq, event_type, ts_dhaka)."""
    session_id = _require_non_empty_str(payload, "session_id")
    seq = _require_int(payload, "seq", min_val=1)

    event_type = _require(payload, "type")
    if not isinstance(event_type, str):
        raise ValidationError("INVALID_FIELD")
    if event_type not in EVENT_TYPES:
        raise ValidationError("UNKNOWN_TYPE")

    ts = parse_timestamp(_require(payload, "ts"))
    received_at = parse_timestamp(_require(payload, "received_at"))
    if received_at < ts:
        raise ValidationError("INVALID_FIELD")

    if event_type == "SESSION_START" and seq != 1:
        raise ValidationError("INVALID_FIELD")

    return session_id, seq, event_type, ts


def validate_event_body(
    payload: dict[str, Any],
    event_type: str,
    known_accounts: frozenset[str] | set[str] | None = None,
    account_owners: dict[str, str] | None = None,
) -> None:
    """Validate event-type-specific fields and account membership."""
    if event_type == "SESSION_START":
        _validate_session_config(payload)
        return

    if event_type == "SESSION_END":
        return

    if event_type == "RULES_UPDATE":
        _require_dict(payload, "rules")
        return

    if event_type == "ANALYST_VERDICT":
        _require_int(payload, "ref_seq", min_val=1)
        _require_enum(payload, "verdict", VERDICTS)
        return

    if event_type == "BENEFICIARY_ADD":
        _validate_customer(payload)
        _validate_beneficiary(payload)
        return

    if event_type == "DEVICE_CHANGE":
        _validate_customer(payload)
        _require_non_empty_str(payload, "old_device_id")
        _require_non_empty_str(payload, "new_device_id")
        return

    if event_type == "LOGIN":
        _validate_customer(payload)
        _require_non_empty_str(payload, "device_id")
        _require_str(payload, "geo")
        _require_bool(payload, "success")
        return

    if event_type == "PASSWORD_RESET":
        _validate_customer(payload)
        _require_non_empty_str(payload, "device_id")
        _require_str(payload, "method")
        return

    if event_type == "SIM_SWAP":
        _validate_customer(payload)
        return

    # Money events
    if event_type == "BILL_PAY":
        _validate_customer(payload)
        account_id = _require_non_empty_str(payload, "account_id")
        _require_int(payload, "amount", min_val=1)
        _require_str(payload, "biller_category")
    elif event_type == "CARD_TXN":
        _validate_customer(payload)
        account_id = _require_non_empty_str(payload, "account_id")
        _require_int(payload, "amount", min_val=1)
        _require_non_empty_str(payload, "card_id")
        _validate_merchant(payload)
        _require_enum(payload, "entry_mode", ENTRY_MODES)
    elif event_type == "MFS_CASHOUT":
        _validate_customer(payload)
        account_id = _require_non_empty_str(payload, "account_id")
        _require_int(payload, "amount", min_val=1)
        _require_non_empty_str(payload, "agent_id")
        _require_str(payload, "geo")
        _validate_optional_memo(payload)
    elif event_type == "REMITTANCE_IN":
        _validate_customer(payload)
        account_id = _require_non_empty_str(payload, "account_id")
        _require_int(payload, "amount", min_val=1)
        _require_str(payload, "source_country")
    elif event_type == "SALARY_CREDIT":
        _validate_customer(payload)
        account_id = _require_non_empty_str(payload, "account_id")
        _require_int(payload, "amount", min_val=1)
        _require_str(payload, "source")
    elif event_type == "TRANSFER":
        _validate_customer(payload)
        account_id = _require_non_empty_str(payload, "account_id")
        _require_int(payload, "amount", min_val=1)
        rail = _require_enum(payload, "rail", RAILS)
        _require_non_empty_str(payload, "device_id")
        _require_str(payload, "geo")
        cp = _validate_counterparty(payload)
        _validate_optional_memo(payload)
        if known_accounts is not None:
            if account_id not in known_accounts:
                raise ValidationError("UNKNOWN_ACCOUNT")
            if rail == "INTERNAL" and cp["account_id"] not in known_accounts:
                raise ValidationError("UNKNOWN_ACCOUNT")
        if account_owners is not None:
            if account_owners.get(account_id) != payload["customer"]["id"]:
                raise ValidationError("INVALID_FIELD")
        return
    else:  # pragma: no cover
        raise ValidationError("UNKNOWN_TYPE")

    if event_type in MONEY_TYPES and known_accounts is not None:
        if account_id not in known_accounts:
            raise ValidationError("UNKNOWN_ACCOUNT")
        if account_owners is not None:
            if account_owners.get(account_id) != payload["customer"]["id"]:
                raise ValidationError("INVALID_FIELD")
