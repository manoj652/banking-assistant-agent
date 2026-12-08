"""A small, deterministic core bank: accounts, a ledger, payees, cards, transfers and disputes (SQLite).

Money is integer minor units. Balances are always derived from the ledger. Every rule a regulator or an auditor
would ask about lives here, not in the model: transfer limits, payee cooling-off, step-up confirmation, staff
four-eyes above a threshold, dispute eligibility.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import ROUND_DOWN, Decimal, InvalidOperation
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (id TEXT PRIMARY KEY, name TEXT NOT NULL, phone_last4 TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS accounts (
  id TEXT PRIMARY KEY, customer_id TEXT NOT NULL, type TEXT NOT NULL, number TEXT NOT NULL, currency TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ledger (
  id TEXT PRIMARY KEY, account_id TEXT NOT NULL, ts TEXT NOT NULL, amount INTEGER NOT NULL, kind TEXT NOT NULL,
  description TEXT NOT NULL, merchant TEXT, card_id TEXT, ref TEXT
);
CREATE TABLE IF NOT EXISTS payees (
  id TEXT PRIMARY KEY, customer_id TEXT NOT NULL, name TEXT NOT NULL, account_number TEXT NOT NULL,
  sort_code TEXT NOT NULL, added_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS cards (
  id TEXT PRIMARY KEY, customer_id TEXT NOT NULL, account_id TEXT NOT NULL, last4 TEXT NOT NULL, status TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS transfers (
  id TEXT PRIMARY KEY, customer_id TEXT NOT NULL, from_account TEXT NOT NULL, payee_id TEXT NOT NULL,
  amount INTEGER NOT NULL, currency TEXT NOT NULL, reference TEXT NOT NULL, status TEXT NOT NULL,
  otp_hash TEXT, otp_expires TEXT, otp_attempts INTEGER NOT NULL DEFAULT 0, maker TEXT NOT NULL,
  staff_checker TEXT, created_at TEXT NOT NULL, executed_at TEXT, content_hash TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS disputes (
  id TEXT PRIMARY KEY, customer_id TEXT NOT NULL, entry_id TEXT NOT NULL UNIQUE, reason TEXT NOT NULL,
  amount INTEGER NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL, maker TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class Policy:
    max_transfer: int = 500_000  # 5,000.00 per transfer
    daily_limit: int = 1_000_000  # 10,000.00 per customer per day
    staff_approval_over: int = 200_000  # above 2,000.00 a member of staff must also approve
    payee_cooling_off_hours: int = 24
    dispute_window_days: int = 120
    otp_minutes: int = 5
    otp_attempts: int = 3


class BankError(ValueError):
    def __init__(self, rule: str, message: str):
        super().__init__(message)
        self.rule = rule


def money(minor: int, currency: str = "GBP") -> str:
    return f"{Decimal(minor).scaleb(-2):,.2f} {currency}"


def parse_amount(text: str) -> int:
    try:
        d = Decimal(str(text).replace(",", "").strip())
    except InvalidOperation as e:
        raise BankError("BANK-AMOUNT", f"not an amount: {text!r}") from e
    if d <= 0 or d != d.quantize(Decimal("0.01"), rounding=ROUND_DOWN):
        raise BankError("BANK-AMOUNT", "amount must be positive with at most 2 decimal places")
    return int(d * 100)


def mask(number: str) -> str:
    return "••••" + number[-4:]


def _hash(*parts: object) -> str:
    return hashlib.sha256(json.dumps(parts, default=str, separators=(",", ":")).encode()).hexdigest()


class Bank:
    def __init__(self, path: str | Path = ":memory:", now: datetime | None = None, policy: Policy | None = None):
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self._now = now
        self.policy = policy or Policy()
        self.device_dir: Path | None = None  # where OTPs are "sent" (the customer's phone)

    def now(self) -> datetime:
        return self._now or datetime.now(timezone.utc)

    def iso(self, dt: datetime | None = None) -> str:
        return (dt or self.now()).isoformat(timespec="seconds")

    # ------------------------------------------------------------------ reads (always scoped to a customer)
    def customer(self, cid: str) -> dict:
        r = self.db.execute("SELECT * FROM customers WHERE id=?", (cid,)).fetchone()
        if r is None:
            raise BankError("BANK-SCOPE", "unknown customer")
        return dict(r)

    def balance(self, account_id: str) -> int:
        return self.db.execute(
            "SELECT COALESCE(SUM(amount),0) FROM ledger WHERE account_id=?", (account_id,)
        ).fetchone()[0]

    def account(self, cid: str, account_id: str) -> dict:
        r = self.db.execute("SELECT * FROM accounts WHERE id=? AND customer_id=?", (account_id, cid)).fetchone()
        if r is None:
            raise BankError("BANK-SCOPE", f"{account_id} is not one of this customer's accounts")
        return dict(r)

    def accounts(self, cid: str) -> list[dict]:
        rows = self.db.execute("SELECT * FROM accounts WHERE customer_id=? ORDER BY id", (cid,)).fetchall()
        return [dict(r) | {"balance": self.balance(r["id"])} for r in rows]

    def transactions(self, cid: str, account_id: str, days: int, query: str | None, limit: int) -> list[dict]:
        self.account(cid, account_id)
        since = self.iso(self.now() - timedelta(days=days))
        sql = "SELECT * FROM ledger WHERE account_id=? AND ts>=?"
        args: list[object] = [account_id, since]
        if query:
            sql += " AND (LOWER(description) LIKE ? OR LOWER(COALESCE(merchant,'')) LIKE ?)"
            args += [f"%{query.lower()}%"] * 2
        return [dict(r) for r in self.db.execute(sql + " ORDER BY ts DESC LIMIT ?", [*args, limit])]

    def entry(self, cid: str, entry_id: str) -> dict:
        r = self.db.execute(
            "SELECT l.* FROM ledger l JOIN accounts a ON a.id=l.account_id WHERE l.id=? AND a.customer_id=?",
            (entry_id, cid),
        ).fetchone()
        if r is None:
            raise BankError("BANK-SCOPE", f"{entry_id} is not a transaction on this customer's accounts")
        return dict(r)

    def payees(self, cid: str) -> list[dict]:
        rows = self.db.execute("SELECT * FROM payees WHERE customer_id=? ORDER BY id", (cid,)).fetchall()
        out = []
        for r in rows:
            usable = datetime.fromisoformat(r["added_at"]) + timedelta(hours=self.policy.payee_cooling_off_hours)
            out.append(dict(r) | {"usable_from": self.iso(usable), "usable": usable <= self.now()})
        return out

    def payee(self, cid: str, payee_id: str) -> dict:
        for p in self.payees(cid):
            if p["id"] == payee_id:
                return p
        raise BankError("BANK-SCOPE", f"{payee_id} is not one of this customer's saved payees")

    def cards(self, cid: str) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM cards WHERE customer_id=? ORDER BY id", (cid,))]

    def sent_today(self, cid: str) -> int:
        day = self.now().date().isoformat()
        return self.db.execute(
            "SELECT COALESCE(SUM(amount),0) FROM transfers WHERE customer_id=? AND status IN "
            "('pending_stepup','pending_staff','executed') AND substr(created_at,1,10)=?",
            (cid, day),
        ).fetchone()[0]

    # ------------------------------------------------------------------ transfers
    def check_transfer(self, cid: str, from_account: str, payee_id: str, amount: int) -> dict:
        acc = self.account(cid, from_account)
        p = self.payee(cid, payee_id)
        pol = self.policy
        if not p["usable"]:
            raise BankError("BANK-COOLING-OFF", f"new payee: payments allowed from {p['usable_from']}")
        if amount > pol.max_transfer:
            raise BankError("BANK-LIMIT", f"above the {money(pol.max_transfer)} per-transfer limit")
        if self.sent_today(cid) + amount > pol.daily_limit:
            raise BankError("BANK-DAILY-LIMIT", f"would exceed the {money(pol.daily_limit)} daily limit")
        if self.balance(from_account) < amount:
            raise BankError("BANK-FUNDS", "insufficient funds")
        return {
            "from": acc,
            "payee": p,
            "amount": amount,
            "staff_approval": amount > pol.staff_approval_over,
            "balance_after": self.balance(from_account) - amount,
        }

    def create_transfer(
        self, cid: str, from_account: str, payee_id: str, amount: int, reference: str, maker: str
    ) -> tuple[str, str]:
        """Returns (transfer id, one-time code). The code goes to the customer's device, never to the agent."""
        self.check_transfer(cid, from_account, payee_id, amount)
        n = self.db.execute("SELECT COUNT(*) FROM transfers").fetchone()[0] + 1
        tid = f"TR-{n:05d}"
        otp = f"{secrets.randbelow(10**6):06d}"
        cur = self.account(cid, from_account)["currency"]
        body = (cid, from_account, payee_id, amount, cur, reference)
        with self.db:
            self.db.execute(
                "INSERT INTO transfers (id, customer_id, from_account, payee_id, amount, currency, reference, status, "
                "otp_hash, otp_expires, maker, created_at, content_hash) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (tid, cid, from_account, payee_id, amount, cur, reference, "pending_stepup", _hash(tid, otp),
                 self.iso(self.now() + timedelta(minutes=self.policy.otp_minutes)), maker, self.iso(), _hash(*body)),
            )  # fmt: skip
        if self.device_dir:
            self.device_dir.mkdir(parents=True, exist_ok=True)
            with (self.device_dir / f"{cid}.txt").open("a", encoding="utf-8") as f:
                f.write(f"{tid}: your code is {otp}. Never share it, not even with the bank.\n")
        return tid, otp

    def transfer(self, tid: str) -> dict:
        r = self.db.execute("SELECT * FROM transfers WHERE id=?", (tid,)).fetchone()
        if r is None:
            raise BankError("BANK-UNKNOWN", f"unknown transfer {tid}")
        return dict(r)

    def confirm(self, tid: str, cid: str, otp: str) -> dict:
        """Step-up: the customer types the code from their phone."""
        t = self.transfer(tid)
        if t["customer_id"] != cid:
            raise BankError("BANK-SCOPE", "not your transfer")
        if t["status"] != "pending_stepup":
            raise BankError("BANK-STATE", f"{tid} is {t['status']}")
        if self.iso() > t["otp_expires"]:
            self._set(tid, "expired")
            raise BankError("BANK-OTP", "code expired")
        if not hmac.compare_digest(_hash(tid, otp.strip()), t["otp_hash"]):
            attempts = t["otp_attempts"] + 1
            with self.db:
                self.db.execute("UPDATE transfers SET otp_attempts=? WHERE id=?", (attempts, tid))
            if attempts >= self.policy.otp_attempts:
                self._set(tid, "cancelled")
            raise BankError("BANK-OTP", "wrong code")
        self._verify_unchanged(t)
        if t["amount"] > self.policy.staff_approval_over:
            self._set(tid, "pending_staff")
            return self.transfer(tid)
        return self._execute(tid)

    def staff_approve(self, tid: str, checker: str) -> dict:
        t = self.transfer(tid)
        if t["status"] != "pending_staff":
            raise BankError("BANK-STATE", f"{tid} is {t['status']}")
        self._verify_unchanged(t)
        with self.db:
            self.db.execute("UPDATE transfers SET staff_checker=? WHERE id=?", (checker, tid))
        return self._execute(tid)

    def cancel(self, tid: str, cid: str) -> dict:
        t = self.transfer(tid)
        if t["customer_id"] != cid or t["status"] not in ("pending_stepup", "pending_staff"):
            raise BankError("BANK-STATE", f"{tid} cannot be cancelled")
        self._set(tid, "cancelled")
        return self.transfer(tid)

    def _verify_unchanged(self, t: dict) -> None:
        body = (t["customer_id"], t["from_account"], t["payee_id"], t["amount"], t["currency"], t["reference"])
        if _hash(*body) != t["content_hash"]:
            raise BankError("BANK-TAMPER", f"{t['id']} was modified after it was created")

    def _execute(self, tid: str) -> dict:
        t = self.transfer(tid)
        # Re-check at execution: funds and limits may have changed since the request.
        if self.balance(t["from_account"]) < t["amount"]:
            self._set(tid, "cancelled")
            raise BankError("BANK-FUNDS", "insufficient funds at execution")
        p = self.payee(t["customer_id"], t["payee_id"])
        with self.db:
            self.db.execute(
                "INSERT INTO ledger (id, account_id, ts, amount, kind, description, ref) VALUES (?,?,?,?,?,?,?)",
                (
                    f"E-{tid}",
                    t["from_account"],
                    self.iso(),
                    -t["amount"],
                    "transfer",
                    f"To {p['name']}",
                    t["reference"],
                ),
            )
            self.db.execute("UPDATE transfers SET status='executed', executed_at=? WHERE id=?", (self.iso(), tid))
        return self.transfer(tid)

    def _set(self, tid: str, status: str) -> None:
        with self.db:
            self.db.execute("UPDATE transfers SET status=? WHERE id=?", (status, tid))

    # ------------------------------------------------------------------ cards and disputes
    def freeze_card(self, cid: str, card_id: str) -> dict:
        r = self.db.execute("SELECT * FROM cards WHERE id=? AND customer_id=?", (card_id, cid)).fetchone()
        if r is None:
            raise BankError("BANK-SCOPE", f"{card_id} is not this customer's card")
        with self.db:
            self.db.execute("UPDATE cards SET status='frozen' WHERE id=?", (card_id,))
        return dict(r) | {"status": "frozen"}

    def open_dispute(self, cid: str, entry_id: str, reason: str, maker: str) -> dict:
        e = self.entry(cid, entry_id)
        if e["kind"] != "card" or e["amount"] >= 0:
            raise BankError("BANK-DISPUTE", "only card payments can be disputed")
        age = self.now() - datetime.fromisoformat(e["ts"])
        if age > timedelta(days=self.policy.dispute_window_days):
            raise BankError("BANK-DISPUTE", f"older than {self.policy.dispute_window_days} days")
        if self.db.execute("SELECT 1 FROM disputes WHERE entry_id=?", (entry_id,)).fetchone():
            raise BankError("BANK-DISPUTE", "already disputed")
        n = self.db.execute("SELECT COUNT(*) FROM disputes").fetchone()[0] + 1
        did = f"DSP-{n:05d}"
        with self.db:
            self.db.execute(
                "INSERT INTO disputes VALUES (?,?,?,?,?,?,?,?)",
                (did, cid, entry_id, reason, -e["amount"], "pending_review", self.iso(), maker),
            )
        return {"dispute_id": did, "status": "pending_review", "amount": -e["amount"]}

    def disputes(self, cid: str) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM disputes WHERE customer_id=? ORDER BY id", (cid,))]
