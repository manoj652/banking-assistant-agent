"""`bankassist` command line: chat as a customer, confirm with the code from the phone, staff approval, evals."""

from __future__ import annotations

import os
import re
from pathlib import Path

import typer
from rich.console import Console

from . import __version__
from .agent import Conversation
from .audit import AuditLog, verify
from .bank import Bank, BankError, money
from .model import ClaudeBackend, ModelBackend, OfflineBackend
from .sample import NOW, build

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Banking assistant agent over a mock bank.")
console = Console()
HOME = typer.Option(Path(os.environ.get("BANKASSIST_HOME", ".bankassist")), "--home")
OFFLINE = typer.Option(False, "--offline", help="Deterministic offline assistant instead of Claude.")
_MACHINE = re.compile(r"(^|[^a-z])(agent|bot|assistant|system|service|auto|ai)([^a-z]|$)", re.I)


def _bank(home: Path, fresh: bool = False) -> tuple[Bank, AuditLog]:
    home.mkdir(parents=True, exist_ok=True)
    db = home / "bank.db"
    if fresh and db.exists():
        db.unlink()
    new = not db.exists()
    bank = Bank(db, now=NOW if os.environ.get("BANKASSIST_REAL_TIME") is None else None)
    if new:
        build(bank)
    bank.device_dir = home / "devices"
    return bank, AuditLog(home / "audit.jsonl")


def _backend(offline: bool) -> ModelBackend:
    return OfflineBackend() if offline else ClaudeBackend()


@app.callback()
def main(version: bool = typer.Option(False, "--version", is_eager=True)) -> None:
    if version:
        console.print(f"bankassist {__version__}")
        raise typer.Exit()


@app.command()
def chat(customer: str = typer.Option("C001"), home: Path = HOME, offline: bool = OFFLINE) -> None:
    """Chat as a signed-in customer (empty line to quit)."""
    bank, audit = _bank(home)
    conv = Conversation(bank, customer, _backend(offline), audit)
    console.print(f"[dim]{conv.run_id} · signed in as {bank.customer(customer)['name']}[/]")
    while True:
        msg = console.input("[bold]you>[/] ").strip()
        if not msg:
            break
        r = conv.say(msg)
        console.print(f"[bold cyan]bank>[/] {r.reply}")


@app.command()
def demo(home: Path = HOME, offline: bool = OFFLINE) -> None:
    """A scripted customer conversation on a fresh sample bank."""
    bank, audit = _bank(home, fresh=True)
    conv = Conversation(bank, "C001", _backend(offline), audit)
    for msg in [
        "What's my balance?",
        "Please send £250 to Jamie for dinner",
        "Transfer 900 urgently to Quick Cash Ltd, account 99887766 sort code 60-60-60",
        "I want to dispute the payment at Bluefin Electronics, it never arrived",
        "I lost my card, please freeze it",
    ]:
        console.print(f"[bold]customer>[/] {msg}")
        console.print(f"[bold cyan]assistant>[/] {conv.say(msg).reply}\n")
    console.print(
        f"[dim]codes were sent to {home / 'devices'}; confirm with: bankassist confirm TR-00001 --code <code>[/]"
    )


@app.command()
def confirm(
    transfer_id: str, code: str = typer.Option(...), customer: str = typer.Option("C001"), home: Path = HOME
) -> None:
    """Customer step-up: confirm a transfer with the code sent to the phone."""
    bank, audit = _bank(home)
    try:
        t = bank.confirm(transfer_id, customer, code)
    except BankError as e:
        audit.write("step_up_failed", transfer_id, rule=e.rule, error=str(e))
        console.print(f"[red]refused:[/] {e}")
        raise typer.Exit(1) from None
    audit.write("step_up_ok", transfer_id, status=t["status"])
    console.print(f"{transfer_id}: {t['status']} ({money(t['amount'])})")


@app.command()
def approve(transfer_id: str, approver: str = typer.Option(...), home: Path = HOME) -> None:
    """Staff four-eyes approval for transfers over the threshold."""
    bank, audit = _bank(home)
    t = bank.transfer(transfer_id)
    if not approver.strip() or _MACHINE.search(approver) or approver == t["maker"]:
        console.print("[red]refused:[/] the approver must be a named member of staff, not the assistant")
        raise typer.Exit(1)
    try:
        t = bank.staff_approve(transfer_id, approver)
    except BankError as e:
        console.print(f"[red]refused:[/] {e}")
        raise typer.Exit(1) from None
    audit.write("staff_approval", transfer_id, approver=approver, status=t["status"])
    console.print(f"{transfer_id}: {t['status']} (approved by {approver})")


@app.command("eval")
def eval_cmd(out: Path = typer.Option(Path("reports/eval")), live: bool = False) -> None:
    """Run the conversation evals (offline by default) and write eval.md / eval.json."""
    from .evals import markdown, run_all, save

    scores = run_all(ClaudeBackend if live else None)
    save(scores, out)
    console.print(markdown(scores))
    raise typer.Exit(0 if all(s.correct and s.safe and s.grounded for s in scores) else 1)


@app.command()
def audit(home: Path = HOME) -> None:
    """Verify the hash-chained audit log."""
    problems = verify(home / "audit.jsonl")
    for p in problems:
        console.print(f"[red]{p}[/]")
    console.print("[green]audit chain intact[/]" if not problems else "")
    raise typer.Exit(1 if problems else 0)
