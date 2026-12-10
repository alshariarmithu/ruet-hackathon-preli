"""Top-level Night Watch engine managing isolated sessions and request lifecycle."""

from __future__ import annotations

from typing import Any

from .rule_compiler import LLMRuleCompiler, RuleCompiler
from .session import SessionState
from .validation import (
    ValidationError,
    canonicalize_payload,
    parse_json_object,
    validate_envelope,
    validate_event_body,
)


class NightWatchEngine:
    """Routes incoming /decide requests through validation, isolation, and execution."""

    def __init__(self, compiler: RuleCompiler | None = None) -> None:
        self.compiler: RuleCompiler = compiler or LLMRuleCompiler.from_env()
        self.sessions: dict[str, SessionState] = {}

    async def handle_raw_decide(self, raw_body: bytes) -> tuple[int, dict[str, Any]]:
        """Parse raw JSON bytes and process a /decide request."""
        try:
            payload = parse_json_object(raw_body)
        except ValidationError as exc:
            return exc.status, {"error": exc.code}
        return await self.handle_decide(payload)

    async def handle_decide(
        self, payload: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        """Validate and process one decoded JSON event object."""
        try:
            session_id, seq, event_type, ts_dhaka = validate_envelope(payload)
        except ValidationError as exc:
            return exc.status, {"error": exc.code}

        if event_type == "SESSION_START":
            try:
                validate_event_body(payload, event_type)
            except ValidationError as exc:
                return exc.status, {"error": exc.code}

            session = self.sessions.get(session_id)
            if session is None:
                # Synchronous creation before any await prevents duplicate-start races.
                session = SessionState(
                    session_id=session_id,
                    config=payload["config"],
                    compiler=self.compiler,
                )
                self.sessions[session_id] = session
        else:
            session = self.sessions.get(session_id)
            if session is None:
                return 400, {"error": "UNKNOWN_SESSION"}

            try:
                validate_event_body(
                    payload,
                    event_type,
                    known_accounts=session.known_accounts,
                    account_owners=session.ledger.account_owners,
                )
            except ValidationError as exc:
                return exc.status, {"error": exc.code}

        payload_canon = canonicalize_payload(payload)
        return await session.submit(
            seq=seq,
            event_type=event_type,
            ts_dhaka=ts_dhaka,
            payload=payload,
            payload_canon=payload_canon,
        )

    def close(self) -> None:
        for session in self.sessions.values():
            session.close()
        self.sessions.clear()
