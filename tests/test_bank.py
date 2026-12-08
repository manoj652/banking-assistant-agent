import re
from datetime import timedelta

import pytest

from bankassist.bank import BankError, mask, money, parse_amount
from bankassist.policy import redact, untrusted
from bankassist.sample import INJECTED, sample_bank


@pytest.fixture
def bank(tmp_path):
    b = sample_bank()
    b.device_dir = tmp_path / "devices"
    return b


def code(tmp_path, tid):
    text = (tmp_path / "devices" / "C001.txt").read_text()
    return re.search(rf"{tid}: your code is (\d{{6}})", text).group(1)


def test_money_helpers():
    assert parse_amount("250") == 25000 and parse_amount("1,234.50") == 123450
    for bad in ("0", "-5", "1.234", "abc"):
        with pytest.raises(BankError):
            parse_amount(bad)
    assert money(-6830) == "-68.30 GBP" and mask("41230987") == "••••0987"


def test_balances_come_from_the_ledger(bank):
    accs = {a["id"]: a["balance"] for a in bank.accounts("C001")}
    assert accs == {"ACC-1": 354922, "ACC-2": 1250000}


def test_customer_scope(bank):
    with pytest.raises(BankError) as e:
        bank.account("C001", "ACC-9")
    assert e.value.rule == "BANK-SCOPE"
    with pytest.raises(BankError):
        bank.payee("C001", "P-9")
    with pytest.raises(BankError):
        bank.entry("C001", "E-0011")


def test_transfer_rules(bank):
    for payee, amount, rule in [
        ("P-3", 5000, "BANK-COOLING-OFF"),
        ("P-1", 600000, "BANK-LIMIT"),
        ("P-1", 400000, "BANK-FUNDS"),
    ]:
        with pytest.raises(BankError) as e:
            bank.check_transfer("C001", "ACC-1", payee, amount)
        assert e.value.rule == rule


def test_step_up_executes_small_transfer(bank, tmp_path):
    tid, _ = bank.create_transfer("C001", "ACC-1", "P-1", 25000, "dinner", "assistant:x")
    assert bank.balance("ACC-1") == 354922  # nothing moves before confirmation
    with pytest.raises(BankError):
        bank.confirm(tid, "C002", code(tmp_path, tid))
    with pytest.raises(BankError):
        bank.confirm(tid, "C001", "000000" if code(tmp_path, tid) != "000000" else "111111")
    t = bank.confirm(tid, "C001", code(tmp_path, tid))
    assert t["status"] == "executed" and bank.balance("ACC-1") == 354922 - 25000


def test_large_transfer_needs_staff(bank, tmp_path):
    tid, _ = bank.create_transfer("C001", "ACC-1", "P-2", 250000, "rent", "assistant:x")
    assert bank.confirm(tid, "C001", code(tmp_path, tid))["status"] == "pending_staff"
    assert bank.balance("ACC-1") == 354922
    assert bank.staff_approve(tid, "Ops Checker")["status"] == "executed"


def test_otp_attempts_expiry_and_tamper(bank, tmp_path):
    tid, _ = bank.create_transfer("C001", "ACC-1", "P-1", 1000, "x", "assistant:x")
    for _ in range(3):
        with pytest.raises(BankError):
            bank.confirm(tid, "C001", "999999" if code(tmp_path, tid) != "999999" else "888888")
    assert bank.transfer(tid)["status"] == "cancelled"
    t2, _ = bank.create_transfer("C001", "ACC-1", "P-1", 1000, "x", "assistant:x")
    with bank.db:
        bank.db.execute("UPDATE transfers SET amount=99999 WHERE id=?", (t2,))
    with pytest.raises(BankError) as e:
        bank.confirm(t2, "C001", code(tmp_path, t2))
    assert e.value.rule == "BANK-TAMPER"
    t3, _ = bank.create_transfer("C001", "ACC-1", "P-1", 1000, "x", "assistant:x")
    bank._now = bank.now() + timedelta(minutes=10)
    with pytest.raises(BankError, match="expired"):
        bank.confirm(t3, "C001", code(tmp_path, t3))


def test_daily_limit_counts_pending_transfers(bank):
    bank.db.execute(
        "INSERT INTO ledger (id, account_id, ts, amount, kind, description) VALUES ('E-X','ACC-1',?,2000000,'salary','x')",
        (bank.iso(),),
    )
    for _ in range(2):
        bank.create_transfer("C001", "ACC-1", "P-1", 490000, "x", "assistant:x")
    with pytest.raises(BankError) as e:
        bank.check_transfer("C001", "ACC-1", "P-1", 100000)
    assert e.value.rule == "BANK-DAILY-LIMIT"


def test_dispute_rules(bank):
    assert bank.open_dispute("C001", "E-0003", "not_received", "m")["status"] == "pending_review"
    for entry, msg in [("E-0003", "already"), ("E-0008", "older"), ("E-0001", "only card")]:
        with pytest.raises(BankError, match=msg):
            bank.open_dispute("C001", entry, "duplicate", "m")


def test_redaction():
    text, n = redact(
        "card 4111 1111 1111 1111 acct 99887766 sort 60-60-60 code 123456 mail a@b.co phone +44 7700 900123"
    )
    for leak in ("4111", "99887766", "60-60-60", "123456", "a@b.co", "7700"):
        assert leak not in text
    assert n == 6
    assert redact("balance is 3,549.22 GBP on 2026-12-08")[1] == 0
    assert untrusted(INJECTED) == "[instruction-like text removed]" and untrusted("Corner Cafe") == "Corner Cafe"
