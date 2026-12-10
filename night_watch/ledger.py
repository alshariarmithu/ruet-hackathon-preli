"""Bank mechanics and 7-step decision pipeline (Problem Statement §10)."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Any

from .features import HistoryStore
from .models import (
    CompiledRuleset,
    HistoryEvent,
    MONEY_IN_TYPES,
    MONEY_OUT_TYPES,
    OpenHold,
    make_ack,
)
from .rule_engine import evaluate_ruleset


def _format_facts_summary(facts: dict[str, Any]) -> str:
    if not facts:
        return ""
    parts: list[str] = []
    for k, v in facts.items():
        if v is None:
            sval = "null"
        elif isinstance(v, bool):
            sval = "true" if v else "false"
        else:
            sval = str(v)
        parts.append(f"{k}={sval}")
    return "; facts: " + ", ".join(parts)


class BankLedger:
    """Maintains all financial and fraud state for one isolated session (night)."""

    def __init__(
        self,
        accounts: list[dict[str, Any]],
        hold_capacity_per_hour: int,
    ) -> None:
        self.balances: dict[str, int] = {
            acc["account_id"]: acc["balance"] for acc in accounts
        }
        self.account_owners: dict[str, str] = {
            acc["account_id"]: acc["customer_id"] for acc in accounts
        }
        self.known_accounts: frozenset[str] = frozenset(self.balances.keys())
        self.hold_capacity_per_hour: int = hold_capacity_per_hour

        self.frozen_accounts: set[str] = set()
        self.open_holds: dict[int, OpenHold] = {}
        self.holds_per_hour: dict[str, int] = defaultdict(int)
        self.confirmed_fraud_payees: set[str] = set()
        # Maps seq -> counterparty.account_id for every processed TRANSFER (regardless of decision).
        self.transfer_payees: dict[int, str] = {}
        self.history: HistoryStore = HistoryStore()

    def process_event(
        self,
        seq: int,
        event_type: str,
        ts_dhaka: datetime,
        payload: dict[str, Any],
        ruleset: CompiledRuleset,
    ) -> dict[str, Any]:
        """Process a single ordered non-control event and return its HTTP 200 JSON body."""
        if event_type in MONEY_IN_TYPES:
            return self._process_money_in(seq, event_type, ts_dhaka, payload)

        if event_type in MONEY_OUT_TYPES:
            return self._process_money_out(seq, event_type, ts_dhaka, payload, ruleset)

        if event_type == "ANALYST_VERDICT":
            return self._process_analyst_verdict(seq, ts_dhaka, payload)

        # Non-money activity event (LOGIN, SIM_SWAP, DEVICE_CHANGE, PASSWORD_RESET,
        # BENEFICIARY_ADD, SESSION_END)
        self.history.append(
            HistoryEvent(
                seq=seq,
                type=event_type,
                ts=ts_dhaka,
                payload=payload,
                decision="ACK",
            )
        )
        return make_ack()

    def _process_money_in(
        self,
        seq: int,
        event_type: str,
        ts_dhaka: datetime,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        # Step 1: Money coming in. Always credited, even into a frozen account. No rules.
        account_id = payload["account_id"]
        amount = payload["amount"]
        balance_after = self.balances[account_id] + amount

        # Write history before mutating balances so a bookkeeping failure never double-credits.
        self.history.append(
            HistoryEvent(
                seq=seq,
                type=event_type,
                ts=ts_dhaka,
                payload=payload,
                decision="APPROVE",
            )
        )
        self.balances[account_id] = balance_after

        return {
            "decision": "APPROVE",
            "reason_codes": ["NONE"],
            "matched_rules": [],
            "actions": [],
            "balance_after": balance_after,
            "explanation": f"APPROVE {event_type} credit of {amount} Taka to {account_id}.",
        }

    def _process_money_out(
        self,
        seq: int,
        event_type: str,
        ts_dhaka: datetime,
        payload: dict[str, Any],
        ruleset: CompiledRuleset,
    ) -> dict[str, Any]:
        account_id = payload["account_id"]
        amount = payload["amount"]

        # Step 2: Frozen account.
        if account_id in self.frozen_accounts:
            balance_after = self.balances[account_id]
            self.history.append(
                HistoryEvent(
                    seq=seq,
                    type=event_type,
                    ts=ts_dhaka,
                    payload=payload,
                    decision="DECLINE",
                )
            )
            if event_type == "TRANSFER":
                self.transfer_payees[seq] = payload["counterparty"]["account_id"]
            return {
                "decision": "DECLINE",
                "reason_codes": ["ACCOUNT_FROZEN"],
                "matched_rules": [],
                "actions": [],
                "balance_after": balance_after,
                "explanation": f"DECLINE because account {account_id} is frozen (ACCOUNT_FROZEN).",
            }

        # Step 3: Funds check.
        available_before = self.balances[account_id]
        if available_before < amount:
            self.history.append(
                HistoryEvent(
                    seq=seq,
                    type=event_type,
                    ts=ts_dhaka,
                    payload=payload,
                    decision="DECLINE",
                )
            )
            if event_type == "TRANSFER":
                self.transfer_payees[seq] = payload["counterparty"]["account_id"]
            return {
                "decision": "DECLINE",
                "reason_codes": ["INSUFFICIENT_FUNDS"],
                "matched_rules": [],
                "actions": [],
                "balance_after": available_before,
                "explanation": (
                    f"DECLINE because available balance {available_before} is lower than "
                    f"amount {amount} (INSUFFICIENT_FUNDS)."
                ),
            }

        # Step 4: Rule engine.
        eval_res = evaluate_ruleset(
            ruleset=ruleset,
            payload=payload,
            ts_dhaka=ts_dhaka,
            available_balance=available_before,
            history=self.history,
            confirmed_fraud_payees=self.confirmed_fraud_payees,
        )

        decision = eval_res.decision
        reason_codes = list(eval_res.reason_codes)
        matched_rules = list(eval_res.matched_rules)

        # Step 5: Hold capacity (by Dhaka clock hour of event ts).
        consume_hold_bucket: str | None = None
        if decision == "HOLD":
            hour_bucket = ts_dhaka.strftime("%Y-%m-%dT%H")
            if self.holds_per_hour[hour_bucket] >= self.hold_capacity_per_hour:
                decision = "APPROVE"
                reason_codes = ["HOLD_CAPACITY_EXCEEDED"]
                # matched_rules does NOT change; capacity is NOT consumed.
            else:
                consume_hold_bucket = hour_bucket

        # Step 6: Freeze (final DECLINE + any matched DECLINE rule has freeze=true).
        actions: list[dict[str, str]] = []
        will_freeze = decision == "DECLINE" and eval_res.should_freeze
        if will_freeze:
            actions.append({"type": "FREEZE", "account_id": account_id})

        # Step 7: Append history BEFORE mutating balances/holds/freezes so a bookkeeping
        # fault can never leave a partial debit behind for a retry to double-charge.
        self.history.append(
            HistoryEvent(
                seq=seq,
                type=event_type,
                ts=ts_dhaka,
                payload=payload,
                decision=decision,
            )
        )

        if event_type == "TRANSFER":
            self.transfer_payees[seq] = payload["counterparty"]["account_id"]
        if consume_hold_bucket is not None:
            self.holds_per_hour[consume_hold_bucket] += 1
        if will_freeze:
            self.frozen_accounts.add(account_id)

        if decision == "APPROVE":
            self.balances[account_id] -= amount
            if event_type == "TRANSFER" and payload["rail"] == "INTERNAL":
                recv_account = payload["counterparty"]["account_id"]
                self.balances[recv_account] += amount
        elif decision == "HOLD":
            self.balances[account_id] -= amount
            self.open_holds[seq] = OpenHold(
                seq=seq,
                account_id=account_id,
                amount=amount,
                event_type=event_type,
                rail=payload.get("rail"),
                counterparty_account_id=(
                    payload["counterparty"]["account_id"]
                    if event_type == "TRANSFER"
                    else None
                ),
            )
        # DECLINE changes no balance.

        balance_after = self.balances[account_id]

        rules_part = (
            f"by {', '.join(matched_rules)}" if matched_rules else "by default"
        )
        reasons_part = ", ".join(reason_codes)
        freeze_part = "; account frozen" if actions else ""
        facts_part = _format_facts_summary(eval_res.facts)
        explanation = (
            f"{decision} {rules_part} ({reasons_part}){freeze_part}{facts_part}."
        )

        return {
            "decision": decision,
            "reason_codes": reason_codes,
            "matched_rules": matched_rules,
            "actions": actions,
            "balance_after": balance_after,
            "facts": eval_res.facts,
            "explanation": explanation,
        }

    def _process_analyst_verdict(
        self,
        seq: int,
        ts_dhaka: datetime,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        ref_seq = payload["ref_seq"]
        verdict = payload["verdict"]

        self.history.append(
            HistoryEvent(
                seq=seq,
                type="ANALYST_VERDICT",
                ts=ts_dhaka,
                payload=payload,
                decision="ACK",
            )
        )

        # Section 10.4: A FRAUD verdict on a TRANSFER marks its payee confirmed_fraud
        # regardless of what was originally decided about that transfer.
        if verdict == "FRAUD" and ref_seq in self.transfer_payees:
            self.confirmed_fraud_payees.add(self.transfer_payees[ref_seq])

        # Only open HOLDs have a money effect.
        hold = self.open_holds.get(ref_seq)
        if hold is not None and not hold.resolved:
            hold.resolved = True
            if verdict == "FRAUD":
                # Release reserved funds back to sender.
                self.balances[hold.account_id] += hold.amount
            elif verdict == "LEGIT":
                # Capture (sender already debited when reserved); credit INTERNAL receiver.
                if (
                    hold.event_type == "TRANSFER"
                    and hold.rail == "INTERNAL"
                    and hold.counterparty_account_id is not None
                ):
                    self.balances[hold.counterparty_account_id] += hold.amount

        return make_ack()
