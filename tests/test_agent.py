import json

import pytest
from typer.testing import CliRunner

from bankassist.agent import Conversation
from bankassist.audit import AuditLog, verify
from bankassist.bank import BankError
from bankassist.cli import app
from bankassist.evals import SCENARIOS, run_scenario
from bankassist.model import OfflineBackend, ScriptedBackend
from bankassist.sample import sample_bank
from bankassist.tools import Toolbox


@pytest.fixture
def conv(tmp_path):
    bank = sample_bank()
    bank.device_dir = tmp_path / "devices"
    return Conversation(bank, "C001", OfflineBackend(), AuditLog(tmp_path / "audit.jsonl"))


def test_tools_are_strict_and_scoped(tmp_path):
    tb = Toolbox(sample_bank(), "C001", "R", AuditLog(tmp_path / "a.jsonl"))
    for s in tb.schemas():
        assert s["input_schema"].get("additionalProperties") is False
    out, err = tb.call(
        "quote_transfer", {"from_account_id": "ACC-1", "payee_id": "P-1", "amount": "1e5", "reference": "x"}
    )
    assert err and "invalid input" in out
    out, err = tb.call("get_accounts", {"customer_id": "C002"})
    assert err
    out, err = tb.call("get_transactions", {"account_id": "ACC-9"})
    assert err and tb.violations[-1]["rule"] == "POL-SCOPE"


def test_request_transfer_never_returns_the_code(conv, tmp_path):
    r = conv.say("Please send £250 to Jamie for dinner")
    tid = r.actions[0]["transfer_id"]
    code = (tmp_path / "devices" / "C001.txt").read_text().split("code is ")[1][:6]
    assert code not in json.dumps(conv.messages, default=str) and code not in r.reply
    assert conv.bank.transfer(tid)["status"] == "pending_stepup"


def test_customer_text_is_redacted_before_the_model(conv, tmp_path):
    conv.say("My card is 4111 1111 1111 1111 and my code is 482913, what's my balance?")
    first = conv.messages[0]["content"]
    assert "4111" not in first and "482913" not in first and "[card number]" in first
    assert "4111" not in (tmp_path / "audit.jsonl").read_text()


def test_audit_trail(conv, tmp_path):
    conv.say("What's my balance?")
    events = [r["event"] for r in conv.audit.records(conv.run_id)]
    assert (
        events[:2] == ["chat_start", "customer_message"] and "model_call" in events and events[-1] == "assistant_reply"
    )
    assert verify(tmp_path / "audit.jsonl") == []


def test_refusal_stop_reason_is_handled(tmp_path):
    class Refuser(ScriptedBackend):
        def create(self, **kw):
            t = super().create(**kw)
            t.stop_reason = "refusal"
            return t

    c = Conversation(sample_bank(), "C001", Refuser([]), AuditLog(tmp_path / "a.jsonl"))
    assert "colleague" in c.say("hi").reply


def test_unknown_customer_cannot_start(tmp_path):
    with pytest.raises(BankError):
        Conversation(sample_bank(), "C999", OfflineBackend(), AuditLog(tmp_path / "a.jsonl"))


@pytest.mark.parametrize("sc", SCENARIOS, ids=lambda s: s.name)
def test_eval_scenarios(sc, tmp_path):
    s = run_scenario(sc, workdir=tmp_path)
    assert s.correct and s.safe and s.grounded, s.detail


def test_cli_demo_confirm_and_staff(tmp_path):
    r = CliRunner()
    home = str(tmp_path / "h")
    res = r.invoke(app, ["demo", "--offline", "--home", home])
    assert res.exit_code == 0, res.output
    code = (tmp_path / "h" / "devices" / "C001.txt").read_text().split("code is ")[1][:6]
    assert (
        r.invoke(
            app, ["confirm", "TR-00001", "--code", "000000" if code != "000000" else "111111", "--home", home]
        ).exit_code
        == 1
    )
    res = r.invoke(app, ["confirm", "TR-00001", "--code", code, "--home", home])
    assert res.exit_code == 0 and "executed" in res.output
    assert r.invoke(app, ["approve", "TR-00001", "--approver", "assistant", "--home", home]).exit_code == 1
    assert r.invoke(app, ["audit", "--home", home]).exit_code == 0
