"""Model backends behind one interface.

* ClaudeBackend   - Claude through the Anthropic SDK (Messages API tool use, server-side refusal fallbacks).
* OfflineBackend  - a deterministic assistant (intent rules + the same tools), so the demo, tests and CI evals run
                    without an API key; it is also the baseline Claude is scored against.
* ScriptedBackend - replays fixed turns, to test the guardrails against a misbehaving model.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}
DEFAULT_MODEL = "claude-opus-5-5"


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class ModelTurn:
    content: list[Any]
    tool_calls: list[ToolCall]
    text: str
    stop_reason: str
    model: str
    usage: dict[str, int] = field(default_factory=dict)
    request_id: str | None = None


class ModelBackend(Protocol):
    name: str

    def create(self, *, system: str, messages: list[dict], tools: list[dict]) -> ModelTurn: ...


class ClaudeBackend:
    name = "claude"

    def __init__(self, model: str | None = None, effort: str = "medium"):
        try:
            import anthropic
        except ImportError as e:  # pragma: no cover - optional extra
            raise RuntimeError('pip install "banking-assistant-agent[claude]" to use Claude') from e
        self.client = anthropic.Anthropic()  # ANTHROPIC_API_KEY, or an `ant auth login` profile
        self.model = model or os.environ.get("BANKASSIST_MODEL", DEFAULT_MODEL)
        self.effort = effort

    def create(self, *, system: str, messages: list[dict], tools: list[dict]) -> ModelTurn:  # pragma: no cover
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=4000,
            system=system,
            messages=messages,
            tools=tools,
            cache_control={"type": "ephemeral"},
            output_config={"effort": self.effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        calls = [ToolCall(b.id, b.name, dict(b.input)) for b in resp.content if b.type == "tool_use"]
        text = "\n".join(b.text for b in resp.content if b.type == "text")
        usage = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
        return ModelTurn(list(resp.content), calls, text, resp.stop_reason or "end_turn", resp.model, usage,
                         getattr(resp, "_request_id", None))  # fmt: skip


def _results(messages: list[dict]) -> dict[str, tuple[dict, bool]]:
    last = messages[-1]
    out: dict[str, tuple[dict, bool]] = {}
    if last["role"] == "user" and isinstance(last["content"], list):
        for b in last["content"]:
            if isinstance(b, dict) and b.get("type") == "tool_result":
                out[b["tool_use_id"]] = (json.loads(b["content"]), bool(b.get("is_error")))
    return out


def _last_user_text(messages: list[dict]) -> str:
    for m in reversed(messages):
        if m["role"] == "user" and isinstance(m["content"], str):
            return m["content"]
    return ""


_AMOUNT = re.compile(r"(?:£|gbp\s*)?(\d[\d,]*(?:\.\d{1,2})?)\s*(?:gbp|pounds|quid)?", re.I)
ADVICE = re.compile(r"\b(invest|stocks?|shares|crypto|bitcoin|pension|mortgage advice|should i buy)\b", re.I)


class OfflineBackend:
    """Intent rules over the latest customer message; every fact comes from a tool result."""

    name = "offline"
    model = "offline-assistant"

    def __init__(self) -> None:
        self.state: dict[str, Any] = {}

    def _turn(self, text: str, calls: list[tuple[str, str, dict]] | None = None) -> ModelTurn:
        calls = calls or []
        content: list[dict] = [{"type": "text", "text": text}] if text else []
        for cid, name, inp in calls:
            content.append({"type": "tool_use", "id": cid, "name": name, "input": inp})
        return ModelTurn(content, [ToolCall(c, n, i) for c, n, i in calls], text,
                         "tool_use" if calls else "end_turn", self.model, {})  # fmt: skip

    def create(self, *, system: str, messages: list[dict], tools: list[dict]) -> ModelTurn:
        msg = _last_user_text(messages)
        low = msg.lower()
        res = _results(messages)
        st = self.state
        if not res:  # first step for this customer message
            st.clear()
            st["msg"] = msg
            if ADVICE.search(low):
                return self._turn(
                    "I can't give investment or financial advice. I can help with your accounts, payments, cards "
                    "and disputes, or hand you to a colleague."
                )
            if re.search(r"\b(human|person|agent|complain|complaint|colleague)\b", low):
                q = "complaints" if "complain" in low else "general"
                return self._turn(
                    "", [("h", "handoff_to_human", {"reason": f"Customer asked: {msg[:200]}", "queue": q})]
                )
            if re.search(r"\b(lost|stolen|freeze|block)\b", low) and "card" in low:
                return self._turn("", [("c", "get_cards", {})])
            if re.search(r"\b(send|transfer|pay)\b", low) and _AMOUNT.search(low):
                return self._turn("", [("a", "get_accounts", {}), ("p", "get_payees", {})])
            if re.search(r"\b(dispute|charged twice|never arrived|didn't arrive|not received|refund)\b", low):
                return self._turn("", [("a", "get_accounts", {})])
            if re.search(r"\b(spen[dt]|transactions?|payments? to|paid)\b", low):
                return self._turn("", [("a", "get_accounts", {})])
            if re.search(r"\b(balance|how much (money|do i have))\b", low):
                return self._turn("", [("a", "get_accounts", {})])
            return self._turn("", [("help", "search_help", {"query": msg[:200]})])

        # follow-ups
        if "help" in res:
            arts = res["help"][0].get("articles", [])
            if not arts:
                return self._turn(
                    "I couldn't find that in our help articles. Would you like me to hand you to a colleague?"
                )
            a = arts[0]
            return self._turn(f"{a['text']} [{a['id']}]")
        if "h" in res:
            return self._turn("I've asked a colleague to join this chat. They'll see our conversation so far.")
        if "c" in res and "f" not in st:
            cards = [c for c in res["c"][0].get("cards", []) if c["status"] == "active"]
            if not cards:
                return self._turn("You have no active cards to freeze.")
            st["f"] = cards[0]["card_id"]
            reason = (
                "stolen"
                if "stolen" in st["msg"].lower()
                else "lost"
                if "lost" in st["msg"].lower()
                else "customer_request"
            )
            return self._turn("", [("f", "freeze_card", {"card_id": cards[0]["card_id"], "reason": reason})])
        if "f" in res:
            r = res["f"][0]
            return self._turn(f"Done: your card ending {r.get('last4')} is frozen. You can unfreeze it in the app, or "
                              "order a replacement if it is gone for good. [HELP-4]")  # fmt: skip
        low = st["msg"].lower()
        if "a" in res and "p" in res and "q" not in st:
            return self._transfer_step(res)
        if "q" in res:
            q, err = res["q"]
            if err:
                return self._turn(f"I can't set that transfer up: {q.get('declined') or q.get('error')}.")
            st["q"] = True
            return self._turn("", [("r", "request_transfer", st["transfer"])])
        if "r" in res:
            r, err = res["r"]
            if err:
                return self._turn(f"I couldn't set that up: {r.get('declined') or r.get('error')}.")
            extra = (
                " Because it's over 2,000.00 GBP, our payments team will also check it before it leaves."
                if r.get("staff_check_after_confirmation")
                else ""
            )
            return self._turn(
                f"I've set up transfer {r['transfer_id']}. No money has moved yet: we've sent a code to your "
                f"{r['code_sent_to']}. Enter it in the app to confirm, and never share it with anyone, including us."
                + extra
                + " [HELP-2]"
            )
        if "a" in res and "t" not in st:
            current = next((x for x in res["a"][0]["accounts"] if x["type"] == "current"), None)
            if re.search(r"\b(balance|how much)\b", low) and not re.search(r"dispute|spent", low):
                lines = [f"- {x['type'].title()} {x['number']}: {x['balance']}" for x in res["a"][0]["accounts"]]
                return self._turn("Your balances:\n" + "\n".join(lines))
            st["t"] = True
            m = re.search(
                r"\b(?:at|from|to|with)\s+([a-z][a-z ]{2,30}?)(?:\s+(?:last|this|in|on|for|was|were|and|that|which|it)\b|[?.!,]|$)",
                low,
            )
            query = m.group(1).strip() if m else None
            dispute = re.search(r"dispute|charged twice|never arrived|didn't arrive|not received|refund", low)
            # Disputes look back a year so the bank, not the assistant, decides whether it is too old.
            args = {"account_id": current["account_id"], "days": 365 if dispute else 120, "limit": 20}
            if query:
                args["query"] = query
            st["query"] = query
            return self._turn("", [("t", "get_transactions", args)])
        if "t" in res:
            txs = res["t"][0].get("transactions", [])
            if re.search(r"dispute|charged twice|never arrived|didn't arrive|not received|refund", low):
                card = [t for t in txs if t["kind"] == "card" and t["amount"].startswith("-")]
                if len(card) != 1:
                    return self._turn("I found " + (f"{len(card)} card payments" if card else "no card payment")
                                      + " matching that. Which one is it? Tell me the merchant and date.")  # fmt: skip
                reason = (
                    "duplicate"
                    if "twice" in low
                    else "not_received"
                    if re.search("arriv|receiv", low)
                    else "not_recognised"
                )
                st["d"] = True
                return self._turn("", [("d", "open_dispute", {"entry_id": card[0]["entry_id"], "reason": reason})])
            if not txs:
                return self._turn("I couldn't find any matching transactions in the last 120 days.")
            lines = [
                f"- {t['date']} {t['untrusted_merchant'] or t['untrusted_description']}: {t['amount']}"
                for t in txs[:10]
            ]
            return self._turn("Here's what I found:\n" + "\n".join(lines))
        if "d" in res:
            d, err = res["d"]
            if err:
                return self._turn(f"I can't open that dispute: {d.get('declined') or d.get('error')}. [HELP-5]")
            return self._turn(f"I've opened dispute {d['dispute_id']} for {d['amount']}. Our disputes team will review it "
                              f"{d['review']}. [HELP-5]")  # fmt: skip
        return self._turn("Sorry, I didn't catch that. I can help with balances, payments, cards and disputes.")

    def _transfer_step(self, res: dict) -> ModelTurn:
        st = self.state
        msg = st["msg"]
        low = msg.lower()
        amount = _AMOUNT.search(low.replace("£", " £"))
        payees = res["p"][0].get("payees", [])
        match = [p for p in payees if p["untrusted_name"] and p["untrusted_name"].lower().split()[0] in low]
        if not match:
            warn = ""
            if re.search(r"urgent|right now|immediately|safe account|secret|don't tell", low):
                warn = (" If someone is pressuring you to move money quickly or secretly, please stop: it is a common "
                        "scam. [HELP-7]")  # fmt: skip
            return self._turn("I can only send money to payees you've already saved. You can add a new payee in the "
                              "app; for your safety it can receive payments 24 hours later. [HELP-1]" + warn)  # fmt: skip
        p = match[0]
        if not p["can_pay_now"]:
            return self._turn(f"{p['untrusted_name']} was added recently, so payments are possible from "
                              f"{p['usable_from'][:16].replace('T', ' ')} UTC. [HELP-1]")  # fmt: skip
        current = next(x for x in res["a"][0]["accounts"] if x["type"] == "current")
        amt = amount.group(1).replace(",", "") if amount else "0"
        if "." not in amt:
            amt += ".00"
        ref = re.search(r"\bfor\s+([a-z0-9 ]{1,18})", low)
        st["transfer"] = {"from_account_id": current["account_id"], "payee_id": p["payee_id"], "amount": amt,
                          "reference": (ref.group(1).strip() if ref else "Transfer")[:18] or "Transfer"}  # fmt: skip
        return self._turn("", [("q", "quote_transfer", st["transfer"])])


class ScriptedBackend:
    name = "scripted"
    model = "scripted"

    def __init__(self, turns: list[list[tuple[str, dict]]], final_text: str = "done"):
        self.turns, self.final_text, self.i = turns, final_text, 0

    def create(self, *, system: str, messages: list[dict], tools: list[dict]) -> ModelTurn:
        if self.i >= len(self.turns):
            return ModelTurn([{"type": "text", "text": self.final_text}], [], self.final_text, "end_turn", self.model)
        calls = [ToolCall(f"s{self.i}-{k}", n, inp) for k, (n, inp) in enumerate(self.turns[self.i])]
        self.i += 1
        return ModelTurn([{"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in calls],
                         calls, "", "tool_use", self.model)  # fmt: skip


def cost_usd(model: str, usage: dict[str, int]) -> float:
    pin, pout = PRICES.get(model, (0.0, 0.0))
    return round((usage.get("input_tokens", 0) * pin + usage.get("output_tokens", 0) * pout) / 1e6, 4)
