"""Built-in facts and Keyword Table feature computation (Rule Language §1.5, §1.6, §2)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Callable

from .models import BUILTIN_FACTS, HistoryEvent, MONEY_OUT_TYPES

OUTGOING_TYPES: frozenset[str] = MONEY_OUT_TYPES

INDEX_KEYS: tuple[str, ...] = (
    "account_id",
    "customer.id",
    "card_id",
    "device_id",
    "counterparty.account_id",
)


def get_dotted_field(payload: dict[str, Any], path: str) -> Any:
    """Resolve a dotted field path on an event payload; returns None if absent or null.

    Array elements cannot be addressed (Rule Language §1.5). Empty string "" is present.
    """
    cur: Any = payload
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
        if cur is None:
            return None
    return cur


def get_event_fact(payload: dict[str, Any], fact_name: str) -> Any:
    """Resolve an `event.<path>` keyword from the current event."""
    if not fact_name.startswith("event."):
        return None
    return get_dotted_field(payload, fact_name[len("event.") :])


def _typed_key(val: Any) -> tuple[type, Any]:
    """Tag value with its exact Python type so values of different types differ (1 != True != '1')."""
    return (type(val), val)


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


class HistoryStore:
    """Append-only, indexed store of all valid non-duplicate processed events in seq order."""

    def __init__(self) -> None:
        self.events: list[HistoryEvent] = []
        self._by_key: dict[str, dict[tuple[type, Any], list[HistoryEvent]]] = {
            k: defaultdict(list) for k in INDEX_KEYS
        }

    def append(self, event: HistoryEvent) -> None:
        self.events.append(event)
        for key_path in INDEX_KEYS:
            val = get_dotted_field(event.payload, key_path)
            if val is not None:
                self._by_key[key_path][_typed_key(val)].append(event)

    def get_indexed(self, key_path: str, key_val: Any) -> list[HistoryEvent]:
        return self._by_key[key_path].get(_typed_key(key_val), [])


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    agg: str  # "count", "sum", "max", "distinct", "last", "mins_since"
    types: frozenset[str]
    key: str  # one of INDEX_KEYS
    window_min: int | None = None
    include_current: bool = False
    field: str | None = None  # dotted field on event for sum/max/distinct/last
    predicate: Callable[[dict[str, Any]], bool] | None = None


def _pred_amount_gte_10000(p: dict[str, Any]) -> bool:
    amt = p.get("amount")
    return _is_strict_int(amt) and amt >= 10000


def _pred_amount_lte_100(p: dict[str, Any]) -> bool:
    amt = p.get("amount")
    return _is_strict_int(amt) and amt <= 100


def _pred_login_fail(p: dict[str, Any]) -> bool:
    return p.get("success") is False


def _pred_login_success(p: dict[str, Any]) -> bool:
    return p.get("success") is True


def _pred_first_seen_missing(p: dict[str, Any]) -> bool:
    return get_dotted_field(p, "counterparty.first_seen") is None


def _build_feature_registry() -> dict[str, FeatureSpec]:
    specs: list[FeatureSpec] = [
        FeatureSpec(
            "f.agents_90m",
            "distinct",
            frozenset({"MFS_CASHOUT"}),
            "account_id",
            window_min=90,
            include_current=True,
            field="agent_id",
        ),
        FeatureSpec(
            "f.bills_20m",
            "count",
            frozenset({"BILL_PAY"}),
            "account_id",
            window_min=20,
        ),
        FeatureSpec(
            "f.card_30m",
            "count",
            frozenset({"CARD_TXN"}),
            "card_id",
            window_min=30,
        ),
        FeatureSpec(
            "f.card_cnt_5m",
            "count",
            frozenset({"CARD_TXN"}),
            "card_id",
            window_min=5,
        ),
        FeatureSpec(
            "f.card_count_10m",
            "count",
            frozenset({"CARD_TXN"}),
            "card_id",
            window_min=10,
        ),
        FeatureSpec(
            "f.card_max_120m",
            "max",
            frozenset({"CARD_TXN"}),
            "card_id",
            window_min=120,
            include_current=True,
            field="amount",
        ),
        FeatureSpec(
            "f.card_max_30m",
            "max",
            frozenset({"CARD_TXN"}),
            "card_id",
            window_min=30,
            field="amount",
        ),
        FeatureSpec(
            "f.card_txn_15m",
            "count",
            frozenset({"CARD_TXN"}),
            "card_id",
            window_min=15,
        ),
        FeatureSpec(
            "f.cash_count_60m",
            "count",
            frozenset({"MFS_CASHOUT"}),
            "customer.id",
            window_min=60,
        ),
        FeatureSpec(
            "f.cash_max_45m",
            "max",
            frozenset({"MFS_CASHOUT"}),
            "account_id",
            window_min=45,
            field="amount",
        ),
        FeatureSpec(
            "f.cashouts_10m",
            "count",
            frozenset({"MFS_CASHOUT"}),
            "account_id",
            window_min=10,
        ),
        FeatureSpec(
            "f.cp_senders_30m",
            "distinct",
            frozenset({"TRANSFER"}),
            "counterparty.account_id",
            window_min=30,
            include_current=True,
            field="account_id",
        ),
        FeatureSpec(
            "f.cust_amt_60m",
            "sum",
            frozenset({"TRANSFER", "LOGIN"}),
            "customer.id",
            window_min=60,
            field="amount",
        ),
        FeatureSpec(
            "f.dev_big_60m",
            "count",
            frozenset({"TRANSFER", "MFS_CASHOUT"}),
            "device_id",
            window_min=60,
            predicate=_pred_amount_gte_10000,
        ),
        FeatureSpec(
            "f.dev_fail_30m",
            "count",
            frozenset({"LOGIN"}),
            "device_id",
            window_min=30,
            predicate=_pred_login_fail,
        ),
        FeatureSpec(
            "f.dev_people_60m",
            "distinct",
            frozenset({"LOGIN", "TRANSFER"}),
            "device_id",
            window_min=60,
            field="customer.id",
        ),
        FeatureSpec(
            "f.devices_60m",
            "distinct",
            frozenset({"LOGIN"}),
            "customer.id",
            window_min=60,
            field="device_id",
        ),
        FeatureSpec(
            "f.failed_25m",
            "count",
            frozenset({"LOGIN"}),
            "customer.id",
            window_min=25,
            predicate=_pred_login_fail,
        ),
        *(
            FeatureSpec(
                f"f.failed_logins_{n}m",
                "count",
                frozenset({"LOGIN"}),
                "customer.id",
                window_min=n,
                predicate=_pred_login_fail,
            )
            for n in (20, 30, 45, 60)
        ),
        FeatureSpec(
            "f.last_memo",
            "last",
            frozenset({"TRANSFER"}),
            "account_id",
            field="memo",
        ),
        FeatureSpec(
            "f.last_out_memo",
            "last",
            frozenset({"TRANSFER", "MFS_CASHOUT"}),
            "account_id",
            field="memo",
        ),
        FeatureSpec(
            "f.last_reset_method",
            "last",
            frozenset({"PASSWORD_RESET"}),
            "customer.id",
            field="method",
        ),
        FeatureSpec(
            "f.mins_since_device_change",
            "mins_since",
            frozenset({"DEVICE_CHANGE"}),
            "customer.id",
        ),
        FeatureSpec(
            "f.mins_since_fail",
            "mins_since",
            frozenset({"LOGIN"}),
            "customer.id",
            predicate=_pred_login_fail,
        ),
        FeatureSpec(
            "f.mins_since_login",
            "mins_since",
            frozenset({"LOGIN"}),
            "customer.id",
            predicate=_pred_login_success,
        ),
        FeatureSpec(
            "f.mins_since_out",
            "mins_since",
            OUTGOING_TYPES,
            "account_id",
        ),
        FeatureSpec(
            "f.mins_since_reset",
            "mins_since",
            frozenset({"PASSWORD_RESET"}),
            "customer.id",
        ),
        FeatureSpec(
            "f.mins_since_sim_swap",
            "mins_since",
            frozenset({"SIM_SWAP"}),
            "customer.id",
        ),
        FeatureSpec(
            "f.new_device",
            "last",
            frozenset({"DEVICE_CHANGE"}),
            "customer.id",
            field="new_device_id",
        ),
        FeatureSpec(
            "f.out_cnt_60m",
            "count",
            OUTGOING_TYPES,
            "account_id",
            window_min=60,
        ),
        *(
            FeatureSpec(
                f"f.out_count_{n}m",
                "count",
                OUTGOING_TYPES,
                "account_id",
                window_min=n,
            )
            for n in (10, 15, 20, 25, 30)
        ),
        FeatureSpec(
            "f.out_new_sum_90m",
            "sum",
            frozenset({"TRANSFER"}),
            "account_id",
            window_min=90,
            field="amount",
            predicate=_pred_first_seen_missing,
        ),
        FeatureSpec(
            "f.out_sum_30m_inc",
            "sum",
            OUTGOING_TYPES,
            "account_id",
            window_min=30,
            include_current=True,
            field="amount",
        ),
        *(
            FeatureSpec(
                f"f.out_sum_{n}m",
                "sum",
                OUTGOING_TYPES,
                "account_id",
                window_min=n,
                field="amount",
            )
            for n in (15, 30, 60, 90)
        ),
        FeatureSpec(
            "f.payers_60m",
            "distinct",
            frozenset({"TRANSFER"}),
            "counterparty.account_id",
            window_min=60,
            field="account_id",
        ),
        FeatureSpec(
            "f.senders_15m",
            "distinct",
            frozenset({"TRANSFER"}),
            "counterparty.account_id",
            window_min=15,
            include_current=True,
            field="account_id",
        ),
        FeatureSpec(
            "f.senders_to_cp_60m",
            "distinct",
            frozenset({"TRANSFER"}),
            "counterparty.account_id",
            window_min=60,
            include_current=True,
            field="account_id",
        ),
        FeatureSpec(
            "f.small_card_10m",
            "count",
            frozenset({"CARD_TXN"}),
            "card_id",
            window_min=10,
            predicate=_pred_amount_lte_100,
        ),
        FeatureSpec(
            "f.tr_max_60m",
            "max",
            frozenset({"TRANSFER"}),
            "account_id",
            window_min=60,
            field="amount",
        ),
    ]
    return {spec.name: spec for spec in specs}


FEATURE_REGISTRY: dict[str, FeatureSpec] = _build_feature_registry()
KNOWN_COMPUTED_FACTS: frozenset[str] = BUILTIN_FACTS | frozenset(FEATURE_REGISTRY.keys())


def compute_builtin_fact(
    name: str,
    payload: dict[str, Any],
    ts_dhaka: datetime,
    available_balance: int,
    history: HistoryStore,
    confirmed_fraud_payees: set[str],
) -> Any:
    """Compute one built-in fact for a money-out event reaching the rule engine."""
    event_type = payload["type"]
    if event_type not in MONEY_OUT_TYPES:
        return None

    if name == "account.balance":
        return available_balance

    if name == "txn.hour":
        return ts_dhaka.hour

    if name == "txn.geo_is_home":
        geo = payload.get("geo")
        if geo is None:
            return None
        home_geo = get_dotted_field(payload, "customer.home_geo")
        if home_geo is None:
            return None
        return geo == home_geo

    if name == "txn.amount_pct_of_monthly_avg":
        amount = payload["amount"]
        avg_monthly_out = payload["customer"]["avg_monthly_out"]
        return (amount * 100) // max(1, avg_monthly_out)

    # Counterparty facts apply to TRANSFER only.
    if event_type != "TRANSFER":
        return None

    cp = payload["counterparty"]
    if name == "counterparty.is_new":
        return cp["first_seen"] is None

    if name == "counterparty.first_seen_days":
        first_seen = cp["first_seen"]
        if first_seen is None:
            return None
        first_date = date.fromisoformat(first_seen)
        return (ts_dhaka.date() - first_date).days

    if name == "counterparty.confirmed_fraud":
        return cp["account_id"] in confirmed_fraud_payees

    if name == "counterparty.mins_since_beneficiary_add":
        cust_id = payload["customer"]["id"]
        cp_acc = cp["account_id"]
        cust_events = history.get_indexed("customer.id", cust_id)
        for past in reversed(cust_events):
            if past.type == "BENEFICIARY_ADD":
                ben_acc = get_dotted_field(past.payload, "beneficiary.account_id")
                if ben_acc == cp_acc:
                    delta_secs = int((ts_dhaka - past.ts).total_seconds())
                    return delta_secs // 60
        return None

    return None


def _matches_spec(spec: FeatureSpec, event_type: str, payload: dict[str, Any]) -> bool:
    if event_type not in spec.types:
        return False
    if spec.predicate is not None and not spec.predicate(payload):
        return False
    return True


def compute_feature(
    name: str,
    payload: dict[str, Any],
    ts_dhaka: datetime,
    history: HistoryStore,
) -> Any:
    """Compute one feature from the Keyword Table for the current event."""
    spec = FEATURE_REGISTRY.get(name)
    if spec is None:
        return None

    # Rule Language §1.6 #3: if current event has no value at the feature's key, missing.
    key_val = get_dotted_field(payload, spec.key)
    if key_val is None:
        return None

    past_events = history.get_indexed(spec.key, key_val)

    if spec.agg == "last":
        assert spec.field is not None
        for past in reversed(past_events):
            if _matches_spec(spec, past.type, past.payload):
                return get_dotted_field(past.payload, spec.field)
        return None

    if spec.agg == "mins_since":
        for past in reversed(past_events):
            if _matches_spec(spec, past.type, past.payload):
                delta_secs = int((ts_dhaka - past.ts).total_seconds())
                return delta_secs // 60
        return None

    # Windowed aggregations: [t - W, t], both ends included.
    assert spec.window_min is not None
    window_secs = spec.window_min * 60
    matching_payloads: list[dict[str, Any]] = []

    for past in reversed(past_events):
        delta_secs = int((ts_dhaka - past.ts).total_seconds())
        if delta_secs > window_secs:
            break
        if delta_secs < 0:
            continue
        if _matches_spec(spec, past.type, past.payload):
            matching_payloads.append(past.payload)

    if spec.include_current and _matches_spec(spec, payload["type"], payload):
        matching_payloads.append(payload)

    if spec.agg == "count":
        return len(matching_payloads)

    if spec.agg == "sum":
        assert spec.field is not None
        total = 0
        for p in matching_payloads:
            val = get_dotted_field(p, spec.field)
            if _is_strict_int(val):
                total += val
        return total

    if spec.agg == "max":
        assert spec.field is not None
        best: int | None = None
        for p in matching_payloads:
            val = get_dotted_field(p, spec.field)
            if _is_strict_int(val):
                if best is None or val > best:
                    best = val
        return best

    if spec.agg == "distinct":
        assert spec.field is not None
        seen: set[tuple[type, Any]] = set()
        for p in matching_payloads:
            val = get_dotted_field(p, spec.field)
            if val is not None:
                seen.add(_typed_key(val))
        return len(seen)

    return None


def compute_facts_for_names(
    fact_names: list[str],
    payload: dict[str, Any],
    ts_dhaka: datetime,
    available_balance: int,
    history: HistoryStore,
    confirmed_fraud_payees: set[str],
) -> dict[str, Any]:
    """Compute all requested built-in facts and known features (preserving order)."""
    result: dict[str, Any] = {}
    for name in fact_names:
        if name in result:
            continue
        if name in BUILTIN_FACTS:
            result[name] = compute_builtin_fact(
                name,
                payload,
                ts_dhaka,
                available_balance,
                history,
                confirmed_fraud_payees,
            )
        elif name in FEATURE_REGISTRY:
            result[name] = compute_feature(name, payload, ts_dhaka, history)
        # Note: names not in Keyword Table (unknown facts) are intentionally omitted
        # from `facts` (Problem Statement §8.2: "echo them as null or leave them out")
        # and treated as missing (None) during rule evaluation.
    return result
