"""Pluggable rule compiler interface and DummyRuleCompiler (hardcoded Night 0 R-1).

Replace DummyRuleCompiler with the full natural-language rule compiler when ready;
the rest of the engine (validation, sequencing, features, rule evaluation, ledger)
depends only on the `RuleCompiler` abstract interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from .models import CompiledRule, CompiledRuleset, RuleOutcome


class CompilationError(Exception):
    """Raised when a ruleset cannot be compiled (mapped to HTTP 422 COMPILATION_FAILED)."""


def build_night_0_initial_ruleset(
    version: str = "R-1",
    default_decision: str = "APPROVE",
    default_reason: str = "NONE",
) -> CompiledRuleset:
    """Hardcoded compiled form of the Night 0 (P-03) initial ruleset R-1.

    Corresponds to Rule Language §1.7 (R-ATO-02):
      "If the customer's SIM was swapped 60 minutes ago or less, and it's a transfer
      to a payee they have never paid before, and on top of both of those either the
      amount is 50000 Taka or more or the account has already sent 1 or more outgoing
      payments (transfers, MFS cash-outs, card payments or bill payments) in the 10
      minutes before this one, then decline it as an account takeover, freeze the
      account, and don't check any further rules."
    """
    r_ato_02 = CompiledRule(
        id="R-ATO-02",
        priority=10,
        enabled=True,
        when={
            "all": [
                {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
                {"fact": "counterparty.is_new", "op": "eq", "value": True},
                {
                    "any": [
                        {"fact": "event.amount", "op": "gte", "value": 50000},
                        {"fact": "f.out_count_10m", "op": "gte", "value": 1},
                    ]
                },
            ]
        },
        then=RuleOutcome(
            decision="DECLINE",
            reason="ACCOUNT_TAKEOVER",
            freeze=True,
        ),
        stop=True,
    )
    return CompiledRuleset(
        version=version,
        default_decision=default_decision,
        default_reason=default_reason,
        rules=(r_ato_02,),
    )


class RuleCompiler(ABC):
    """Interface for compiling natural-language rulesets into CompiledRuleset ASTs."""

    @abstractmethod
    async def compile_initial_ruleset(
        self, raw_ruleset: dict[str, Any]
    ) -> CompiledRuleset:
        """Compile the initial ruleset carried by SESSION_START."""

    @abstractmethod
    async def compile_ruleset_update(
        self,
        raw_ruleset: dict[str, Any],
        current_ruleset: CompiledRuleset,
    ) -> CompiledRuleset:
        """Compile a replacement ruleset carried by RULES_UPDATE."""


class DummyRuleCompiler(RuleCompiler):
    """Dummy compiler: uses hardcoded Night 0 R-1 at start, no-op on RULES_UPDATE.

    TODO: Replace this class with the real NL-to-AST rule compiler when implementing
    the rule-updating engine.
    """

    async def compile_initial_ruleset(
        self, raw_ruleset: dict[str, Any]
    ) -> CompiledRuleset:
        version = str(raw_ruleset.get("version", "R-1"))
        default_obj = raw_ruleset.get("default") or {}
        default_decision = str(default_obj.get("decision", "APPROVE"))
        default_reason = str(default_obj.get("reason", "NONE"))
        return build_night_0_initial_ruleset(
            version=version,
            default_decision=default_decision,
            default_reason=default_reason,
        )

    async def compile_ruleset_update(
        self,
        raw_ruleset: dict[str, Any],
        current_ruleset: CompiledRuleset,
    ) -> CompiledRuleset:
        # Intentionally left empty/dummy: keeps the initial hardcoded ruleset active.
        return current_ruleset
