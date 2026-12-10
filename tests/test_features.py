"""Tests covering all 8 built-in facts and all 49 Keyword Table features."""

from __future__ import annotations

from datetime import datetime

from night_watch.features import (
    FEATURE_REGISTRY,
    HistoryStore,
    compute_builtin_fact,
    compute_feature,
)
from night_watch.models import DHAKA_TZ, HistoryEvent
from tests.helpers import make_customer, make_transfer


def _dt(s: str) -> datetime:
    return datetime.fromisoformat(s).astimezone(DHAKA_TZ)


def test_keyword_table_feature_count_and_names() -> None:
    """Confirm every single feature from Rule Language §2 is registered (49 total)."""
    expected_features = {
        "f.agents_90m",
        "f.bills_20m",
        "f.card_30m",
        "f.card_cnt_5m",
        "f.card_count_10m",
        "f.card_max_120m",
        "f.card_max_30m",
        "f.card_txn_15m",
        "f.cash_count_60m",
        "f.cash_max_45m",
        "f.cashouts_10m",
        "f.cp_senders_30m",
        "f.cust_amt_60m",
        "f.dev_big_60m",
        "f.dev_fail_30m",
        "f.dev_people_60m",
        "f.devices_60m",
        "f.failed_25m",
        "f.failed_logins_20m",
        "f.failed_logins_30m",
        "f.failed_logins_45m",
        "f.failed_logins_60m",
        "f.last_memo",
        "f.last_out_memo",
        "f.last_reset_method",
        "f.mins_since_device_change",
        "f.mins_since_fail",
        "f.mins_since_login",
        "f.mins_since_out",
        "f.mins_since_reset",
        "f.mins_since_sim_swap",
        "f.new_device",
        "f.out_cnt_60m",
        "f.out_count_10m",
        "f.out_count_15m",
        "f.out_count_20m",
        "f.out_count_25m",
        "f.out_count_30m",
        "f.out_new_sum_90m",
        "f.out_sum_30m_inc",
        "f.out_sum_15m",
        "f.out_sum_30m",
        "f.out_sum_60m",
        "f.out_sum_90m",
        "f.payers_60m",
        "f.senders_15m",
        "f.senders_to_cp_60m",
        "f.small_card_10m",
        "f.tr_max_60m",
    }
    assert set(FEATURE_REGISTRY.keys()) == expected_features
    assert len(FEATURE_REGISTRY) == 49


def test_builtin_facts_computation_and_missing_cases() -> None:
    history = HistoryStore()
    cust = make_customer("C-1", avg_monthly_out=0, home_geo="Rajshahi")

    # Add beneficiary at 22:00:00
    ben_ev = {
        "session_id": "S-1",
        "seq": 2,
        "type": "BENEFICIARY_ADD",
        "ts": "2026-12-10T22:00:00+06:00",
        "received_at": "2026-12-10T22:00:00+06:00",
        "customer": cust,
        "beneficiary": {"account_id": "X-9", "bank": "B", "name": "N"},
    }
    history.append(HistoryEvent(2, "BENEFICIARY_ADD", _dt(ben_ev["ts"]), ben_ev, "ACK"))

    # TRANSFER at 22:15:59 (15 full minutes rounded down!)
    tr = make_transfer(
        "S-1",
        3,
        "2026-12-10T22:15:59+06:00",
        customer=cust,
        amount=500,
        geo="Dhaka",
        cp_account_id="X-9",
        first_seen="2026-12-08",
    )
    ts = _dt(tr["ts"])
    fraud_set = {"X-9"}

    assert compute_builtin_fact("account.balance", tr, ts, 75000, history, fraud_set) == 75000
    assert compute_builtin_fact("txn.hour", tr, ts, 75000, history, fraud_set) == 22
    assert compute_builtin_fact("txn.geo_is_home", tr, ts, 75000, history, fraud_set) is False
    # avg_monthly_out=0 -> max(1, 0) = 1 -> floor(500 * 100 / 1) = 50000
    assert compute_builtin_fact("txn.amount_pct_of_monthly_avg", tr, ts, 75000, history, fraud_set) == 50000
    assert compute_builtin_fact("counterparty.is_new", tr, ts, 75000, history, fraud_set) is False
    assert compute_builtin_fact("counterparty.first_seen_days", tr, ts, 75000, history, fraud_set) == 2
    assert compute_builtin_fact("counterparty.confirmed_fraud", tr, ts, 75000, history, fraud_set) is True
    assert compute_builtin_fact("counterparty.mins_since_beneficiary_add", tr, ts, 75000, history, fraud_set) == 15

    # CARD_TXN has no geo and is not TRANSFER -> geo_is_home & counterparty.* must be None
    card = {
        "session_id": "S-1",
        "seq": 4,
        "type": "CARD_TXN",
        "ts": "2026-12-10T22:20:00+06:00",
        "received_at": "2026-12-10T22:20:00+06:00",
        "customer": cust,
        "account_id": "A-1",
        "amount": 100,
        "card_id": "CARD-1",
        "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"},
        "entry_mode": "POS",
    }
    ts_c = _dt(card["ts"])
    assert compute_builtin_fact("txn.geo_is_home", card, ts_c, 75000, history, fraud_set) is None
    assert compute_builtin_fact("counterparty.is_new", card, ts_c, 75000, history, fraud_set) is None
    assert compute_builtin_fact("counterparty.confirmed_fraud", card, ts_c, 75000, history, fraud_set) is None


def test_feature_edge_cases_windows_inclusive_and_missing_key() -> None:
    history = HistoryStore()
    c1 = make_customer("C-1")
    c2 = make_customer("C-2")

    def add(seq: int, ev: dict, decision: str = "APPROVE") -> None:
        history.append(HistoryEvent(seq, ev["type"], _dt(ev["ts"]), ev, decision))

    # 1. Login fail at 22:00, login success at 22:10, device change at 22:12, pwd reset at 22:15
    add(
        2,
        {
            "type": "LOGIN",
            "ts": "2026-12-10T22:00:00+06:00",
            "customer": c1,
            "device_id": "D-1",
            "geo": "Dhaka",
            "success": False,
        },
        "ACK",
    )
    add(
        3,
        {
            "type": "LOGIN",
            "ts": "2026-12-10T22:10:00+06:00",
            "customer": c1,
            "device_id": "D-2",
            "geo": "Dhaka",
            "success": True,
        },
        "ACK",
    )
    add(
        4,
        {
            "type": "DEVICE_CHANGE",
            "ts": "2026-12-10T22:12:00+06:00",
            "customer": c1,
            "old_device_id": "D-1",
            "new_device_id": "D-2",
        },
        "ACK",
    )
    add(
        5,
        {
            "type": "PASSWORD_RESET",
            "ts": "2026-12-10T22:15:00+06:00",
            "customer": c1,
            "device_id": "D-2",
            "method": "CALL_CENTER",
        },
        "ACK",
    )
    # 2. Transfer with memo at 22:20 (new payee, 12000), then transfer WITHOUT memo at 22:25 (known payee, 3000)
    add(
        6,
        make_transfer(
            "S-1",
            6,
            "2026-12-10T22:20:00+06:00",
            account_id="A-1",
            customer=c1,
            amount=12000,
            device_id="D-1",
            cp_account_id="X-MULE",
            first_seen=None,
            memo="urgent",
        ),
        "DECLINE",  # Declined events STILL count in history!
    )
    add(
        7,
        make_transfer(
            "S-1",
            7,
            "2026-12-10T22:25:00+06:00",
            account_id="A-1",
            customer=c1,
            amount=3000,
            device_id="D-1",
            cp_account_id="X-MULE",
            first_seen="2025-01-01",
            memo=None,
        ),
        "APPROVE",
    )
    # Another customer A-2 sending to X-MULE at 22:28
    add(
        8,
        make_transfer(
            "S-1",
            8,
            "2026-12-10T22:28:00+06:00",
            account_id="A-2",
            customer=c2,
            amount=4000,
            device_id="D-1",
            cp_account_id="X-MULE",
            first_seen=None,
        ),
        "APPROVE",
    )
    # MFS cashout at 22:29 with agent AG-1, memo="cash"
    add(
        9,
        {
            "type": "MFS_CASHOUT",
            "ts": "2026-12-10T22:29:00+06:00",
            "customer": c1,
            "account_id": "A-1",
            "amount": 5000,
            "agent_id": "AG-1",
            "geo": "Dhaka",
            "memo": "cash",
        },
        "APPROVE",
    )

    # Current event at 22:30:00 (TRANSFER from A-1 to X-MULE, amount=7000)
    cur = make_transfer(
        "S-1",
        10,
        "2026-12-10T22:30:00+06:00",
        account_id="A-1",
        customer=c1,
        amount=7000,
        device_id="D-1",
        cp_account_id="X-MULE",
        first_seen=None,
    )
    ts_cur = _dt(cur["ts"])

    # Exact window boundary [22:00, 22:30]: failed login at 22:00 IS included in 30m, NOT in 25m!
    assert compute_feature("f.failed_logins_30m", cur, ts_cur, history) == 1
    assert compute_feature("f.failed_25m", cur, ts_cur, history) == 0
    assert compute_feature("f.dev_fail_30m", cur, ts_cur, history) == 1
    assert compute_feature("f.devices_60m", cur, ts_cur, history) == 2
    assert compute_feature("f.dev_people_60m", cur, ts_cur, history) == 2  # C-1 & C-2 on D-1
    assert compute_feature("f.dev_big_60m", cur, ts_cur, history) == 1  # only seq 6 >= 10000
    assert compute_feature("f.new_device", cur, ts_cur, history) == "D-2"
    assert compute_feature("f.last_reset_method", cur, ts_cur, history) == "CALL_CENTER"
    assert compute_feature("f.mins_since_device_change", cur, ts_cur, history) == 18
    assert compute_feature("f.mins_since_reset", cur, ts_cur, history) == 15
    assert compute_feature("f.mins_since_fail", cur, ts_cur, history) == 30
    assert compute_feature("f.mins_since_login", cur, ts_cur, history) == 20
    assert compute_feature("f.mins_since_out", cur, ts_cur, history) == 1

    # f.last_memo: latest earlier TRANSFER of A-1 (seq 7) had NO memo -> None!
    assert compute_feature("f.last_memo", cur, ts_cur, history) is None
    # f.last_out_memo: latest earlier TRANSFER/MFS_CASHOUT of A-1 (seq 9) had "cash"
    assert compute_feature("f.last_out_memo", cur, ts_cur, history) == "cash"

    # Sums & inclusive vs exclusive
    assert compute_feature("f.out_sum_30m", cur, ts_cur, history) == 20000  # 12000 + 3000 + 5000
    assert compute_feature("f.out_sum_30m_inc", cur, ts_cur, history) == 27000  # + 7000 current!
    assert compute_feature("f.out_new_sum_90m", cur, ts_cur, history) == 12000  # only seq 6 has first_seen=None
    assert compute_feature("f.cust_amt_60m", cur, ts_cur, history) == 15000  # transfers 12000+3000, LOGIN skipped
    assert compute_feature("f.tr_max_60m", cur, ts_cur, history) == 12000

    # Payee distinct senders: earlier A-1 & A-2 (2), current A-1 already in set (still 2)
    assert compute_feature("f.payers_60m", cur, ts_cur, history) == 2
    assert compute_feature("f.cp_senders_30m", cur, ts_cur, history) == 2

    # Missing key (§1.6 #3): TRANSFER has NO card_id -> f.card_30m MUST be None (not 0!)
    assert compute_feature("f.card_30m", cur, ts_cur, history) is None
    assert compute_feature("f.small_card_10m", cur, ts_cur, history) is None

    # f.agents_90m on TRANSFER: has account_id so NOT missing, current doesn't qualify -> 1 (AG-1)
    assert compute_feature("f.agents_90m", cur, ts_cur, history) == 1

    # Card features on a CARD_TXN event
    add(
        11,
        {
            "type": "CARD_TXN",
            "ts": "2026-12-10T22:25:00+06:00",
            "customer": c1,
            "account_id": "A-1",
            "amount": 50,
            "card_id": "CARD-7",
            "merchant": {"id": "M-1", "category": "ONLINE", "country": "US"},
            "entry_mode": "ONLINE",
        },
        "APPROVE",
    )
    cur_card = {
        "type": "CARD_TXN",
        "ts": "2026-12-10T22:30:00+06:00",
        "customer": c1,
        "account_id": "A-1",
        "amount": 500,
        "card_id": "CARD-7",
        "merchant": {"id": "M-1", "category": "ONLINE", "country": "US"},
        "entry_mode": "ONLINE",
    }
    assert compute_feature("f.small_card_10m", cur_card, ts_cur, history) == 1
    assert compute_feature("f.card_cnt_5m", cur_card, ts_cur, history) == 1
    assert compute_feature("f.card_max_30m", cur_card, ts_cur, history) == 50
    assert compute_feature("f.card_max_120m", cur_card, ts_cur, history) == 500  # includes current!
    # CARD_TXN has no counterparty.account_id -> f.payers_60m is None!
    assert compute_feature("f.payers_60m", cur_card, ts_cur, history) is None
