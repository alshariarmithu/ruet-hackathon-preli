"""Per-session isolated state, idempotency cache, and out-of-order sequencer."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from .ledger import BankLedger
from .models import CompiledRuleset, HistoryEvent, make_ack
from .rule_compiler import CompilationError, RuleCompiler


@dataclass
class _CachedResponse:
    payload_canon: str
    status: int
    body: dict[str, Any]


@dataclass
class _BufferedEvent:
    seq: int
    event_type: str
    ts_dhaka: datetime
    payload: dict[str, Any]
    payload_canon: str
    arrived_at: float
    futures: list[asyncio.Future[tuple[int, dict[str, Any]]]] = field(
        default_factory=list
    )


class SessionState:
    """Isolated runtime state and sequential event coordinator for a single night."""

    def __init__(
        self,
        session_id: str,
        config: dict[str, Any],
        compiler: RuleCompiler,
    ) -> None:
        self.session_id = session_id
        self.config = config
        self.compiler = compiler
        self.gap_timeout_ms: int = config["gap_timeout_ms"]

        self.ledger = BankLedger(
            accounts=config["accounts"],
            hold_capacity_per_hour=config["hold_capacity_per_hour"],
        )

        # Fallback empty ruleset using config.rules.default in case SESSION_START fails 422.
        raw_rules = config.get("rules") or {}
        default_obj = raw_rules.get("default") or {}
        self.ruleset = CompiledRuleset(
            version=str(raw_rules.get("version", "")),
            default_decision=str(default_obj.get("decision", "APPROVE")),
            default_reason=str(default_obj.get("reason", "NONE")),
            rules=(),
        )

        # Sequencer & idempotency state (all mutations occur synchronously on event loop).
        self.next_seq: int = 1
        self.responses: dict[int, _CachedResponse] = {}
        self.buffer: dict[int, _BufferedEvent] = {}
        self._in_flight: _BufferedEvent | None = None
        self._draining: bool = False
        self._gap_timer: asyncio.TimerHandle | None = None
        self._drain_task: asyncio.Task[None] | None = None
        self._closed: bool = False

    @property
    def known_accounts(self) -> frozenset[str]:
        return self.ledger.known_accounts

    async def submit(
        self,
        seq: int,
        event_type: str,
        ts_dhaka: datetime,
        payload: dict[str, Any],
        payload_canon: str,
    ) -> tuple[int, dict[str, Any]]:
        """Submit a validated event into this session's ordered pipeline."""
        # 1. Already processed: idempotent duplicate or PAYLOAD_MISMATCH.
        cached = self.responses.get(seq)
        if cached is not None:
            if cached.payload_canon == payload_canon:
                return cached.status, cached.body
            return 409, {"error": "PAYLOAD_MISMATCH"}

        # 2. Currently executing in-flight: identical duplicate shares its future.
        if self._in_flight is not None and self._in_flight.seq == seq:
            if self._in_flight.payload_canon != payload_canon:
                return 409, {"error": "PAYLOAD_MISMATCH"}
            fut: asyncio.Future[tuple[int, dict[str, Any]]] = (
                asyncio.get_running_loop().create_future()
            )
            self._in_flight.futures.append(fut)
            return await fut

        # 3. Past seq that was skipped (timed out gap) -> STALE_SEQ.
        if seq < self.next_seq:
            return 409, {"error": "STALE_SEQ"}

        # 4. Already waiting in reorder buffer -> duplicate or PAYLOAD_MISMATCH.
        buffered = self.buffer.get(seq)
        if buffered is not None:
            if buffered.payload_canon != payload_canon:
                return 409, {"error": "PAYLOAD_MISMATCH"}
            fut = asyncio.get_running_loop().create_future()
            buffered.futures.append(fut)
            return await self._await_buffered_future(seq, fut)

        # 5. New valid future or in-order event: place into buffer and trigger drain.
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        self.buffer[seq] = _BufferedEvent(
            seq=seq,
            event_type=event_type,
            ts_dhaka=ts_dhaka,
            payload=payload,
            payload_canon=payload_canon,
            arrived_at=loop.time(),
            futures=[fut],
        )
        self._trigger_drain()
        return await self._await_buffered_future(seq, fut)

    async def _await_buffered_future(
        self, seq: int, fut: asyncio.Future[tuple[int, dict[str, Any]]]
    ) -> tuple[int, dict[str, Any]]:
        try:
            return await fut
        except asyncio.CancelledError:
            if not fut.done():
                fut.cancel()
            entry = self.buffer.get(seq)
            if entry is not None:
                entry.futures = [f for f in entry.futures if not f.done()]
                if not entry.futures:
                    del self.buffer[seq]
                    if not self.buffer:
                        self._cancel_gap_timer()
            raise

    def _trigger_drain(self) -> None:
        if self._draining or self._closed:
            return
        if self.next_seq in self.buffer:
            self._cancel_gap_timer()
            self._draining = True
            self._drain_task = asyncio.get_running_loop().create_task(
                self._drain_loop()
            )
        elif self.buffer:
            self._ensure_gap_timer()

    async def _drain_loop(self) -> None:
        try:
            while not self._closed and self.next_seq in self.buffer:
                self._cancel_gap_timer()
                entry = self.buffer.pop(self.next_seq)
                if all(f.done() for f in entry.futures):
                    # All callers disconnected/timed out before execution; never mutate state.
                    continue
                self._in_flight = entry

                try:
                    status, body = await self._execute_entry(entry)
                except Exception:
                    self._in_flight = None
                    for fut in entry.futures:
                        if not fut.done():
                            fut.set_result((500, {"error": "INTERNAL_ERROR"}))
                    break

                self.responses[entry.seq] = _CachedResponse(
                    payload_canon=entry.payload_canon,
                    status=status,
                    body=body,
                )
                self._in_flight = None
                self.next_seq = entry.seq + 1

                for fut in entry.futures:
                    if not fut.done():
                        fut.set_result((status, body))
        finally:
            if self._in_flight is not None:
                entry = self._in_flight
                self._in_flight = None
                for fut in entry.futures:
                    if not fut.done():
                        fut.set_result((500, {"error": "INTERNAL_ERROR"}))
            self._draining = False
            self._drain_task = None
            if not self._closed:
                if self.next_seq in self.buffer:
                    self._trigger_drain()
                elif self.buffer:
                    self._ensure_gap_timer()

    async def _execute_entry(
        self, entry: _BufferedEvent
    ) -> tuple[int, dict[str, Any]]:
        if entry.event_type == "SESSION_START":
            try:
                compiled = await self.compiler.compile_initial_ruleset(
                    entry.payload["config"]["rules"]
                )
                self.ruleset = compiled
            except (CompilationError, Exception):
                # Rule Language §1.8: night exists with config/accounts, empty rules (default only).
                return 422, {"error": "COMPILATION_FAILED"}

            self.ledger.history.append(
                HistoryEvent(
                    seq=entry.seq,
                    type="SESSION_START",
                    ts=entry.ts_dhaka,
                    payload=entry.payload,
                    decision="ACK",
                )
            )
            return 200, make_ack()

        if entry.event_type == "RULES_UPDATE":
            try:
                compiled = await self.compiler.compile_ruleset_update(
                    entry.payload["rules"],
                    self.ruleset,
                )
                self.ruleset = compiled
            except (CompilationError, Exception):
                # Rule Language §1.8: previous ruleset remains in force; consumes seq.
                return 422, {"error": "COMPILATION_FAILED"}

            self.ledger.history.append(
                HistoryEvent(
                    seq=entry.seq,
                    type="RULES_UPDATE",
                    ts=entry.ts_dhaka,
                    payload=entry.payload,
                    decision="ACK",
                )
            )
            return 200, make_ack()

        body = self.ledger.process_event(
            seq=entry.seq,
            event_type=entry.event_type,
            ts_dhaka=entry.ts_dhaka,
            payload=entry.payload,
            ruleset=self.ruleset,
        )
        return 200, body

    def _ensure_gap_timer(self) -> None:
        if self._gap_timer is not None or self._closed or not self.buffer:
            return
        loop = asyncio.get_running_loop()
        earliest_arrived = min(e.arrived_at for e in self.buffer.values())
        delay_s = max(
            0.0, earliest_arrived + (self.gap_timeout_ms / 1000.0) - loop.time()
        )
        self._gap_timer = loop.call_later(delay_s, self._on_gap_timeout)

    def _cancel_gap_timer(self) -> None:
        if self._gap_timer is not None:
            self._gap_timer.cancel()
            self._gap_timer = None

    def _on_gap_timeout(self) -> None:
        self._gap_timer = None
        if self._closed or self._draining or not self.buffer:
            return
        if self.next_seq not in self.buffer:
            # Skip missing seq(s) up to the earliest buffered seq.
            self.next_seq = min(self.buffer.keys())
        self._trigger_drain()

    def close(self) -> None:
        """Cancel any pending timers and resolve outstanding futures on shutdown."""
        self._closed = True
        self._cancel_gap_timer()
        for entry in self.buffer.values():
            for fut in entry.futures:
                if not fut.done():
                    fut.cancel()
        self.buffer.clear()
