"""Natural-language rule compiler (DeepSeek / OpenAI-compatible LLM + AST verifier).

Also preserves `RuleCompiler`, `CompilationError`, `DummyRuleCompiler`, and
`build_night_0_initial_ruleset` for deterministic unit tests.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import httpx

from .features import FEATURE_REGISTRY
from .models import (
    BUILTIN_FACTS,
    CompiledRule,
    CompiledRuleset,
    DECISIONS,
    EVENT_FIELD_KEYWORDS,
    FRAUD_REASONS,
    RuleOutcome,
)

_ALLOWED_OPS: frozenset[str] = frozenset(
    {
        "eq",
        "neq",
        "gt",
        "gte",
        "lt",
        "lte",
        "in",
        "not_in",
        "contains_any",
        "is_missing",
    }
)
_NUMERIC_OPS: frozenset[str] = frozenset({"gt", "gte", "lt", "lte"})
_LIST_OPS: frozenset[str] = frozenset({"in", "not_in"})
_VALID_FACTS: frozenset[str] = (
    EVENT_FIELD_KEYWORDS | BUILTIN_FACTS | frozenset(FEATURE_REGISTRY.keys())
)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_QUOTED_STR_RE = re.compile(r'"(?:\\.|[^"\\])*"')
_DIGIT_TOKEN_RE = re.compile(r"(?<!\d)\d+(?!\d)")

_SHARED_RULE_CACHE: dict[
    tuple[str, str], tuple[dict[str, Any], RuleOutcome, bool]
] = {}


class CompilationError(Exception):
    """Raised when a ruleset cannot be compiled (mapped to HTTP 422 COMPILATION_FAILED)."""


def _load_dotenv(env_path: Path | None = None) -> None:
    """Load simple KEY=VALUE pairs from .env without overriding existing env vars."""
    path = env_path or (Path(__file__).resolve().parents[1] / ".env")
    if not path.is_file():
        return
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def _strip_code_fences(raw: str) -> str:
    s = raw.strip()
    if s.startswith("```"):
        s = _CODE_FENCE_RE.sub("", s).strip()
    return s


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _validate_condition_ast(cond: Any, depth: int = 0) -> dict[str, Any]:
    """Validate and normalize a condition AST node; raises ValueError on violation."""
    if depth > 10:
        raise ValueError("Condition nesting too deep.")
    if not isinstance(cond, dict):
        raise ValueError(f"Condition node must be an object, got {type(cond).__name__}.")

    keys = set(cond.keys())
    if keys == {"all"}:
        children = cond["all"]
        if not isinstance(children, list):
            raise ValueError("'all' value must be a list.")
        return {"all": [_validate_condition_ast(c, depth + 1) for c in children]}

    if keys == {"any"}:
        children = cond["any"]
        if not isinstance(children, list):
            raise ValueError("'any' value must be a list.")
        return {"any": [_validate_condition_ast(c, depth + 1) for c in children]}

    if keys == {"not"}:
        return {"not": _validate_condition_ast(cond["not"], depth + 1)}

    if "fact" in cond and "op" in cond:
        fact = cond["fact"]
        op = cond["op"]
        if not isinstance(fact, str) or not fact:
            raise ValueError("'fact' must be a non-empty string.")
        if fact not in _VALID_FACTS and not fact.startswith("unknown."):
            raise ValueError(
                f"Unknown fact/feature keyword '{fact}'. Must be an exact Keyword Table entry or 'unknown.<slug>'."
            )
        if not isinstance(op, str) or op not in _ALLOWED_OPS:
            raise ValueError(f"Invalid operator '{op}'.")

        if op == "is_missing":
            return {"fact": fact, "op": "is_missing", "value": None}

        if "value" not in cond:
            raise ValueError(f"Leaf with op='{op}' must include 'value'.")
        val = cond["value"]

        if op in _NUMERIC_OPS:
            if not _is_strict_int(val):
                raise ValueError(
                    f"Operator '{op}' requires an integer value (not bool/str/float), got {val!r}."
                )
        elif op in _LIST_OPS:
            if not isinstance(val, list):
                raise ValueError(f"Operator '{op}' requires a JSON array value.")
        elif op == "contains_any":
            if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
                raise ValueError(
                    "Operator 'contains_any' requires an array of strings."
                )

        return {"fact": fact, "op": op, "value": val}

    raise ValueError(
        f"Invalid condition keys {sorted(keys)!r}; expected all/any/not or fact/op/value."
    )


def _check_windowed_features_in_text(
    cond: dict[str, Any], text_numbers: set[str], unquoted_lower: str
) -> None:
    """Verify every windowed Keyword Table feature matches a digit window present in text (§1.7)."""
    if "all" in cond:
        for child in cond["all"]:
            _check_windowed_features_in_text(child, text_numbers, unquoted_lower)
        return
    if "any" in cond:
        for child in cond["any"]:
            _check_windowed_features_in_text(child, text_numbers, unquoted_lower)
        return
    if "not" in cond:
        _check_windowed_features_in_text(cond["not"], text_numbers, unquoted_lower)
        return
    fact = cond.get("fact")
    if isinstance(fact, str) and fact in FEATURE_REGISTRY:
        spec = FEATURE_REGISTRY[fact]
        if spec.window_min is not None and str(spec.window_min) not in text_numbers:
            raise ValueError(
                f"Window mismatch: feature '{fact}' has a {spec.window_min}-minute window, "
                f"but '{spec.window_min}' does not appear in the rule text. "
                f"Pick the exact Keyword Table feature for the stated window in minutes "
                f"(or 'unknown.<slug>' if no Keyword Table feature has that window)."
            )


def validate_compiled_rule_ast(
    text: str, data: Any
) -> tuple[dict[str, Any], RuleOutcome, bool]:
    """Validate LLM output JSON against Night Watch AST & §1.7 outcome conventions."""
    if not isinstance(data, dict):
        raise ValueError("Top-level output must be a JSON object.")

    if "when" not in data or "then" not in data or "stop" not in data:
        raise ValueError("Output JSON must contain 'when', 'then', and 'stop'.")

    when = _validate_condition_ast(data["when"])

    then = data["then"]
    if not isinstance(then, dict):
        raise ValueError("'then' must be a JSON object.")

    decision = then.get("decision")
    reason = then.get("reason")
    freeze = then.get("freeze", False)
    stop = data.get("stop")

    if not isinstance(decision, str) or decision not in DECISIONS:
        raise ValueError(f"Invalid then.decision: {decision!r}.")
    if not isinstance(reason, str) or reason not in FRAUD_REASONS:
        raise ValueError(f"Invalid then.reason: {reason!r}.")
    if not isinstance(freeze, bool):
        raise ValueError(f"then.freeze must be a boolean, got {freeze!r}.")
    if decision != "DECLINE" and freeze:
        raise ValueError("then.freeze may only be true on DECLINE rules.")
    if not isinstance(stop, bool):
        raise ValueError(f"'stop' must be a boolean, got {stop!r}.")

    # Cross-check §1.7 guaranteed outcome phrases outside double-quoted string literals.
    unquoted = _QUOTED_STR_RE.sub(" ", text).lower()

    # Cross-check §1.7 exact digit rule: any windowed f.* feature's window_min must appear in digits in text.
    text_numbers = set(_DIGIT_TOKEN_RE.findall(unquoted))
    _check_windowed_features_in_text(when, text_numbers, unquoted)

    has_freeze_phrase = "freeze the account" in unquoted
    if has_freeze_phrase != freeze:
        raise ValueError(
            f"Freeze mismatch: text has 'freeze the account'={has_freeze_phrase}, got freeze={freeze}."
        )

    if (
        "don't check any further rules" in unquoted
        or "do not check any further rules" in unquoted
    ):
        if not stop:
            raise ValueError("Stop mismatch: text says don't check any further rules, got stop=false.")
    elif "keep checking the rest" in unquoted:
        if stop:
            raise ValueError("Stop mismatch: text says keep checking the rest, got stop=true.")

    reason_phrases = {
        "account takeover": "ACCOUNT_TAKEOVER",
        "mule activity": "MULE_ACTIVITY",
        "social engineering scam": "SOCIAL_ENGINEERING_SCAM",
        "card testing": "CARD_TESTING",
        "dormant reactivation": "DORMANT_REACTIVATION",
        "no fraud reason": "NONE",
    }
    matched_reasons = [
        code for phrase, code in reason_phrases.items() if phrase in unquoted
    ]
    if len(matched_reasons) == 1 and matched_reasons[0] != reason:
        raise ValueError(
            f"Reason mismatch: text states {matched_reasons[0]}, got {reason}."
        )

    return when, RuleOutcome(decision=decision, reason=reason, freeze=freeze), stop


_SYSTEM_PROMPT = """You are the Night Watch fraud rule compiler for Byte City Bank.
Convert ONE English fraud rule into ONE exact JSON object matching this schema:
{
  "when": <condition>,
  "then": {
    "decision": "APPROVE" | "HOLD" | "DECLINE",
    "reason": "ACCOUNT_TAKEOVER" | "MULE_ACTIVITY" | "SOCIAL_ENGINEERING_SCAM" | "CARD_TESTING" | "DORMANT_REACTIVATION" | "NONE",
    "freeze": <boolean>
  },
  "stop": <boolean>
}

CONDITION SYNTAX (recursive up to 5 levels):
- Leaf: {"fact": "<keyword>", "op": "<op>", "value": <val>}
  Allowed ops: "eq", "neq", "gt", "gte", "lt", "lte", "in", "not_in", "contains_any", "is_missing"
  For "is_missing", always set "value": null.
- Combinators:
  {"all": [<cond>, ...]}   // empty [] is always true
  {"any": [<cond>, ...]}   // empty [] is always false
  {"not": <cond>}

CONVENTIONS:
1. Boundaries:
   - "X or more", "at least X" -> "gte"
   - "X or less", "no more than X" -> "lte"
   - "more than X" -> "gt"
   - "less than X" -> "lt"
2. Negation & Missing:
   - "is not equal to", "is something other than" -> "neq"
   - "it is not the case that ..." -> {"not": ...} wrapping the whole negated group/condition
   - "is missing or null" -> {"fact": ..., "op": "is_missing", "value": null}
3. Lists & Strings:
   - "is one of" -> "in" with array value
   - "is none of" (including 1 element like 'is none of these: "BD"') -> "not_in" with array value
   - "contains any of these, ignoring case: ..." -> "contains_any" with array of strings (keep exact case/spacing/Bangla inside quotes!)
   - "one of an empty list of values, which is never true" -> "in" (or "not_in" if "none of") with []
   - "all of an empty list of conditions are met, which is always true" -> {"all": []}
   - "any of an empty list of conditions ..." -> {"any": []}
4. Strict Types:
   - Booleans are true/false; null is null.
   - If the text names a mismatched type ("the number 1", "the string \\"7000\\""), preserve THAT exact JSON type (1 or "7000")!
5. Unknown / Undefined Facts (CRITICAL):
   - NEVER guess or substitute a different window or fact!
   - If the rule references something NOT in the Keyword Table below (e.g., "risk score", "failed logins in the 12 minutes before this event", "bill payments in the 60 minutes before this event"), emit `"fact": "unknown.<short_snake_slug>"` (e.g., `"unknown.risk_score"` or `"unknown.failed_logins_12m"`).
6. Outcome words (always exact):
   - "approve" -> "APPROVE", "hold" -> "HOLD", "decline" -> "DECLINE"
   - "account takeover" -> "ACCOUNT_TAKEOVER", "mule activity" -> "MULE_ACTIVITY", "social engineering scam" -> "SOCIAL_ENGINEERING_SCAM", "card testing" -> "CARD_TESTING", "dormant reactivation" -> "DORMANT_REACTIVATION", "no fraud reason" -> "NONE"
   - "freeze the account" -> "freeze": true (ONLY on DECLINE), otherwise "freeze": false
   - "don't check any further rules" -> "stop": true; "keep checking the rest" -> "stop": false

PUBLISHED ENUM VALUES:
- event.type: "LOGIN", "DEVICE_CHANGE", "SIM_SWAP", "PASSWORD_RESET", "BENEFICIARY_ADD", "TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY", "SALARY_CREDIT", "REMITTANCE_IN", "ANALYST_VERDICT"
- event.customer.segment: "STUDENT", "SALARIED", "BUSINESS", "ELDERLY", "EXPAT_FAMILY", "GENERAL"
- event.customer.age_band: "18-25", "26-35", "36-45", "46-59", "60+"
- event.rail: "NPSB", "BEFTN", "RTGS", "INTERNAL"
- event.entry_mode: "ONLINE", "POS"
- event.verdict: "FRAUD", "LEGIT"

KEYWORD TABLE — EVENT FIELDS:
- event.type: event type (note: "it's a transfer" means event.type eq "TRANSFER"; "it's an MFS cash-out" -> "MFS_CASHOUT"; "card payment" -> "CARD_TXN"; "bill payment" -> "BILL_PAY")
- event.amount: amount in whole Taka (money events)
- event.account_id: customer's own account at the bank
- event.customer.id: customer id
- event.customer.segment: customer segment
- event.customer.age_band: customer age band ("aged 60 or more" -> "60+")
- event.customer.account_age_days: days since the account was opened
- event.customer.last_active_days: days since customer was last active before tonight
- event.customer.avg_monthly_out: customer's average monthly outgoing amount in Taka
- event.customer.home_geo: customer's usual city or district
- event.geo: where this event was made (transfer, MFS cash-out, login)
- event.device_id: device used (transfer, login, password reset)
- event.rail: transfer rail ("sent by RTGS" -> eq "RTGS")
- event.memo: free text memo on transfer or MFS cash-out
- event.counterparty.account_id: payee's account (transfer)
- event.counterparty.bank: payee's bank (transfer)
- event.counterparty.name: payee's name (transfer)
- event.counterparty.first_seen: date customer first paid this payee, or null
- event.agent_id: MFS agent who paid cash out
- event.card_id: card used (card payment)
- event.merchant.id: merchant (card payment)
- event.merchant.category: what merchant sells (card payment)
- event.merchant.country: merchant's country (card payment)
- event.entry_mode: ONLINE or POS
- event.biller_category: kind of bill (bill payment)
- event.source: who paid salary
- event.source_country: where remittance came from
- event.success: whether login worked
- event.old_device_id / event.new_device_id: device before/after change
- event.method: password reset method
- event.beneficiary.account_id / event.beneficiary.bank / event.beneficiary.name
- event.ref_seq / event.verdict

KEYWORD TABLE — BUILT-IN FACTS:
- account.balance: what customer could still spend from account_id just before this event
- txn.hour: hour in Dhaka when event happened (0-23)
- txn.geo_is_home: whether geo is exactly customer.home_geo
- txn.amount_pct_of_monthly_avg: floor(amount * 100 / max(1, avg_monthly_out)) — amount as % of monthly average outgoing
- counterparty.is_new: whether this is a transfer to a payee this customer has never paid before (first_seen is null; TRANSFER only!)
- counterparty.first_seen_days: days ago (Dhaka calendar) customer first paid this payee (TRANSFER only)
- counterparty.confirmed_fraud: whether bank analysts confirmed this payee as a fraudster (TRANSFER only)
- counterparty.mins_since_beneficiary_add: full minutes since customer last added this payee as a beneficiary (TRANSFER only)

KEYWORD TABLE — FEATURES (WATCH WINDOWS & KEY & INCLUSIVE/EXCLUSIVE CAREFULLY!):
- f.agents_90m: distinct event.agent_id among MFS_CASHOUT of same account_id in 90m (current ALSO counts)
- f.bills_20m: count of earlier BILL_PAY of same account_id in 20m (current does NOT count)
- f.card_cnt_5m: count of earlier CARD_TXN of same card_id in 5m (current does NOT count)
- f.card_count_10m: count of earlier CARD_TXN of same card_id in 10m (current does NOT count)
- f.card_txn_15m: count of earlier CARD_TXN of same card_id in 15m (current does NOT count)
- f.card_30m: count of earlier CARD_TXN of same card_id in 30m (current does NOT count)
- f.card_max_30m: largest amount among earlier CARD_TXN of same card_id in 30m (current does NOT count)
- f.card_max_120m: largest amount among earlier CARD_TXN of same card_id in 120m (current ALSO counts!)
- f.cashouts_10m: count of earlier MFS_CASHOUT of same ACCOUNT (account_id) in 10m (current does NOT count)
- f.cash_count_60m: count of earlier MFS_CASHOUT of same CUSTOMER (customer.id) in 60m (current does NOT count)
- f.cash_max_45m: largest amount among earlier MFS_CASHOUT of same account_id in 45m (current does NOT count)
- f.senders_15m: distinct event.account_id among TRANSFER of same payee (counterparty.account_id) in 15m (current ALSO counts)
- f.cp_senders_30m: distinct event.account_id among TRANSFER of same payee in 30m (current ALSO counts)
- f.payers_60m: distinct event.account_id among earlier TRANSFER of same payee in 60m (current does NOT count!)
- f.senders_to_cp_60m: distinct event.account_id among TRANSFER of same payee in 60m (current ALSO counts!)
- f.cust_amt_60m: sum of event.amount over earlier TRANSFER or LOGIN of same customer.id in 60m (current does NOT count)
- f.dev_big_60m: count of earlier TRANSFER or MFS_CASHOUT of same device_id with amount >= 10000 in 60m (current does NOT count)
- f.dev_fail_30m: count of earlier failed LOGIN of same device_id in 30m (current does NOT count)
- f.dev_people_60m: distinct customer.id among earlier LOGIN or TRANSFER of same device_id in 60m (current does NOT count)
- f.devices_60m: distinct device_id among earlier LOGIN of same customer.id in 60m (current does NOT count)
- f.failed_25m: count of earlier failed LOGIN of same customer.id in 25m (current does NOT count)
- f.failed_logins_20m / f.failed_logins_30m / f.failed_logins_45m / f.failed_logins_60m: count of earlier failed LOGIN of same customer.id in 20/30/45/60m (ONLY 20, 30, 45, 60; current does NOT count)
- f.last_memo: event.memo of latest earlier TRANSFER of same account_id
- f.last_out_memo: event.memo of latest earlier TRANSFER or MFS_CASHOUT of same account_id
- f.last_reset_method: event.method of latest earlier PASSWORD_RESET of same customer.id
- f.new_device: event.new_device_id of latest earlier DEVICE_CHANGE of same customer.id
- f.mins_since_device_change: whole mins since latest earlier DEVICE_CHANGE of same customer.id
- f.mins_since_fail: whole mins since latest earlier failed LOGIN of same customer.id
- f.mins_since_login: whole mins since latest earlier successful LOGIN of same customer.id
- f.mins_since_out: whole mins since latest earlier outgoing payment (TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY) of same account_id
- f.mins_since_reset: whole mins since latest earlier PASSWORD_RESET of same customer.id
- f.mins_since_sim_swap: whole mins since latest earlier SIM_SWAP of same customer.id
- f.out_count_10m / f.out_count_15m / f.out_count_20m / f.out_count_25m / f.out_count_30m / f.out_cnt_60m: count of earlier outgoing payments (TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY) of same account_id in 10/15/20/25/30/60m (current does NOT count)
- f.out_new_sum_90m: sum of amount over earlier TRANSFER of same account_id with missing/null first_seen in 90m (current does NOT count)
- f.out_sum_15m / f.out_sum_30m / f.out_sum_60m / f.out_sum_90m: sum of amount over earlier outgoing payments of same account_id in 15/30/60/90m (current does NOT count!)
- f.out_sum_30m_inc: sum of amount over outgoing payments of same account_id in 30m (current ALSO counts!)
- f.small_card_10m: count of earlier CARD_TXN of same card_id with amount <= 100 in 10m (current does NOT count)
- f.tr_max_60m: largest amount among earlier TRANSFER of same account_id in 60m (current does NOT count)

Note: Notice how "it's a transfer to a payee they have never paid before" maps directly to {"fact": "counterparty.is_new", "op": "eq", "value": true} (since counterparty.is_new is TRANSFER-only!).

EXAMPLES:
1. Text: "If the customer's SIM was swapped 60 minutes ago or less, and it's a transfer to a payee they have never paid before, and on top of both of those either the amount is 50000 Taka or more or the account has already sent 1 or more outgoing payments (transfers, MFS cash-outs, card payments or bill payments) in the 10 minutes before this one, then decline it as an account takeover, freeze the account, and don't check any further rules."
Output: {"when":{"all":[{"fact":"f.mins_since_sim_swap","op":"lte","value":60},{"fact":"counterparty.is_new","op":"eq","value":true},{"any":[{"fact":"event.amount","op":"gte","value":50000},{"fact":"f.out_count_10m","op":"gte","value":1}]}]},"then":{"decision":"DECLINE","reason":"ACCOUNT_TAKEOVER","freeze":true},"stop":true}

2. Text: "Hold it for the analysts as social engineering scam when it is not the case that the merchant's country is none of these: \"BD\", and the memo contains any of these, ignoring case: \"জরুরি\", \"help\", and the customer's risk score is 80 or more, and keep checking the rest."
Output: {"when":{"all":[{"not":{"fact":"event.merchant.country","op":"not_in","value":["BD"]}},{"fact":"event.memo","op":"contains_any","value":["জরুরি","help"]},{"fact":"unknown.risk_score","op":"gte","value":80}]},"then":{"decision":"HOLD","reason":"SOCIAL_ENGINEERING_SCAM","freeze":false},"stop":false}

3. Text: "If whether the payee is new equals the number 1 and the amount equals the string \"7000\" and the memo is missing or null, approve it with no fraud reason, and don't check any further rules."
Output: {"when":{"all":[{"fact":"counterparty.is_new","op":"eq","value":1},{"fact":"event.amount","op":"eq","value":"7000"},{"fact":"event.memo","op":"is_missing","value":null}]},"then":{"decision":"APPROVE","reason":"NONE","freeze":false},"stop":true}

Return ONLY the raw JSON object."""


def build_night_0_initial_ruleset(
    version: str = "R-1",
    default_decision: str = "APPROVE",
    default_reason: str = "NONE",
) -> CompiledRuleset:
    """Hardcoded compiled form of the Night 0 (P-03) initial ruleset R-1."""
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
    """Dummy compiler: uses hardcoded Night 0 R-1 at start, no-op on RULES_UPDATE."""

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
        return current_ruleset


class LLMRuleCompiler(RuleCompiler):
    """Compiles spoken English rules into exact ASTs via DeepSeek/OpenAI-compatible API."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.deepseek.com",
        model: str = "deepseek-chat",
        first_timeout_s: float = 5.0,
        retry_timeout_s: float = 2.5,
        use_cache: bool = True,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.first_timeout_s = first_timeout_s
        self.retry_timeout_s = retry_timeout_s
        self.use_cache = use_cache
        self._client: httpx.AsyncClient | None = None
        self._client_loop: asyncio.AbstractEventLoop | None = None

    @classmethod
    def from_env(cls) -> LLMRuleCompiler:
        _load_dotenv()
        api_key = os.environ.get("LLM_API_KEY") or os.environ.get("DEEPSEEK_API_KEY") or ""
        base_url = os.environ.get("LLM_BASE_URL") or "https://api.deepseek.com"
        model = os.environ.get("LLM_MODEL") or "deepseek-chat"
        return cls(api_key=api_key, base_url=base_url, model=model)

    def _get_client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        if self._client is None or self._client.is_closed or self._client_loop is not loop:
            self._client = httpx.AsyncClient(base_url=self.base_url)
            self._client_loop = loop
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None
        self._client_loop = None

    async def compile_initial_ruleset(
        self, raw_ruleset: dict[str, Any]
    ) -> CompiledRuleset:
        return await self._compile_ruleset(raw_ruleset)

    async def compile_ruleset_update(
        self,
        raw_ruleset: dict[str, Any],
        current_ruleset: CompiledRuleset,
    ) -> CompiledRuleset:
        return await self._compile_ruleset(raw_ruleset)

    async def _compile_ruleset(self, raw_ruleset: dict[str, Any]) -> CompiledRuleset:
        version = str(raw_ruleset.get("version", ""))
        default_obj = raw_ruleset.get("default") or {}
        default_decision = str(default_obj.get("decision", "APPROVE"))
        default_reason = str(default_obj.get("reason", "NONE"))
        raw_rules = raw_ruleset.get("rules") or []

        enabled_tasks: list[tuple[int, dict[str, Any]]] = []
        compiled_slots: list[CompiledRule | None] = [None] * len(raw_rules)

        for idx, r in enumerate(raw_rules):
            rule_id = str(r["id"])
            priority = int(r["priority"])
            enabled = bool(r["enabled"])
            if not enabled:
                # Disabled rules are skipped completely (Rule Language §1.2); save API latency.
                compiled_slots[idx] = CompiledRule(
                    id=rule_id,
                    priority=priority,
                    enabled=False,
                    when={"any": []},
                    then=RuleOutcome("APPROVE", "NONE", freeze=False),
                    stop=False,
                )
            else:
                enabled_tasks.append((idx, r))

        if enabled_tasks:
            if not self.api_key:
                raise CompilationError("Missing LLM_API_KEY / DEEPSEEK_API_KEY.")

            results = await asyncio.gather(
                *(self._compile_single_rule(r) for _, r in enabled_tasks)
            )
            for (idx, _), compiled_rule in zip(enabled_tasks, results):
                compiled_slots[idx] = compiled_rule

        final_rules = tuple(r for r in compiled_slots if r is not None)
        return CompiledRuleset(
            version=version,
            default_decision=default_decision,
            default_reason=default_reason,
            rules=final_rules,
        )

    async def _compile_single_rule(self, raw_rule: dict[str, Any]) -> CompiledRule:
        rule_id = str(raw_rule["id"])
        priority = int(raw_rule["priority"])
        text = str(raw_rule["text"])

        cache_key = (self.model, text)
        if self.use_cache and cache_key in _SHARED_RULE_CACHE:
            when, outcome, stop = _SHARED_RULE_CACHE[cache_key]
            return CompiledRule(
                id=rule_id,
                priority=priority,
                enabled=True,
                when=when,
                then=outcome,
                stop=stop,
            )

        messages: list[dict[str, str]] = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": f"Rule text:\n{text}"},
        ]

        last_err: Exception | None = None
        for attempt, timeout_s in enumerate((self.first_timeout_s, self.retry_timeout_s)):
            try:
                content = await self._call_chat_completions(messages, timeout_s)
                parsed = json.loads(_strip_code_fences(content))
                when, outcome, stop = validate_compiled_rule_ast(text, parsed)
                if self.use_cache:
                    _SHARED_RULE_CACHE[cache_key] = (when, outcome, stop)
                return CompiledRule(
                    id=rule_id,
                    priority=priority,
                    enabled=True,
                    when=when,
                    then=outcome,
                    stop=stop,
                )
            except (httpx.HTTPError, asyncio.TimeoutError) as exc:
                last_err = exc
                if attempt == 1:
                    break
            except (json.JSONDecodeError, ValueError) as exc:
                last_err = exc
                if attempt == 1:
                    break
                messages.append({"role": "assistant", "content": content if "content" in locals() else "{}"})
                messages.append(
                    {
                        "role": "user",
                        "content": f"Your JSON failed validation with error: {exc}\nFix it and return ONLY the valid JSON object.",
                    }
                )

        raise CompilationError(f"Failed to compile rule {rule_id}: {last_err}") from last_err

    async def _call_chat_completions(
        self, messages: list[dict[str, str]], timeout_s: float
    ) -> str:
        client = self._get_client()
        resp = await client.post(
            "/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "messages": messages,
                "temperature": 0,
                "max_tokens": 800,
                "response_format": {"type": "json_object"},
            },
            timeout=timeout_s,
        )
        if resp.status_code >= 400:
            raise CompilationError(
                f"LLM API returned HTTP {resp.status_code}: {resp.text[:300]}"
            )
        payload = resp.json()
        try:
            return str(payload["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(f"Unexpected LLM response shape: {payload!r}") from exc
