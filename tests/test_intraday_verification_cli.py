"""The one-command review fails closed and never fetches data implicitly."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import verify_intraday as cli


@pytest.mark.parametrize("args", [[], ["--interim"], ["--online"], ["--verbose", "--online"]])
def test_workflow_flags(monkeypatch, args, capsys):
    commands = []

    def collect(command, **kw):
        assert kw["cwd"] == cli.ROOT and command[1] == "-I"
        commands.append([Path(command[2]).name, *command[3:]])
        return SimpleNamespace(returncode=0, stdout=b"individual results\n")

    monkeypatch.setattr(cli.subprocess, "run", collect)
    assert cli.main(args) == 0
    assert {c[0] for c in commands} == {
        "run_intraday.py",
        "audit_intraday.py",
        "bootstrap_moments.py",
        "pairing.py",
        "replication.py",
        "influence.py",
        "early_warning.py",
        "reserve.py",
        "quality.py",
        "sampling.py",
        "venue.py",
        "constraint.py",
        "universe.py",
        "depth.py",
        "quotes.py",
        "interval_audit.py",
        "point_loss.py",
        "observation_schedule.py",
        "check_pilot.py",
    }
    assert all("--online" not in c and "--download" not in c for c in commands[:-1])
    assert commands[-1][0] == "check_pilot.py"
    assert ("--online" in commands[-1]) == ("--online" in args)
    assert ("--final" in commands[-1]) == ("--interim" not in args)
    assert ("individual results" in capsys.readouterr().out) == ("--verbose" in args)


def test_first_failure_visible_without_verbose(monkeypatch, capsys):
    monkeypatch.setattr(
        cli.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=1, stdout=b"bad digest\n")
    )
    assert cli.main([]) == 1
    output = capsys.readouterr()
    assert "bad digest" in output.out and "Verified published" not in output.out
    assert "run_intraday.py verify" in output.err
