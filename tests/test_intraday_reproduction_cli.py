"""The historical replay is opt-in, does not touch the prospective chain and stops on a failed audit."""

import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import reproduce_intraday as runner


def forbid(*args, **kw):
    pytest.fail("an execution was not expected")


def run_args(tmp):
    return ["--cache", str(tmp / "data cache"), "--out", str(tmp / "private")]


def test_preview_quotes_each_argument_for_the_local_shell():
    path = r"D:\Model tests\Lee's $cache\script.py"
    command = ["python", "-I", path, "--out", "two words"]
    assert shlex.split(runner.display_command(command, windows=False)) == command
    assert runner.display_command(command, windows=True) == (
        r"& 'python' '-I' 'D:\Model tests\Lee''s $cache\script.py' '--out' 'two words'"
    )


def test_preview_lists_exact_work_without_creating_a_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runner.subprocess, "run", forbid)
    assert runner.main([*run_args(tmp_path), "--plan", "--download", "--extensions"]) == 0
    output = capsys.readouterr().out
    jobs = list(runner.plan(tmp_path / "data cache", tmp_path, download=True, native=None, extensions=True))
    lines = output.splitlines()
    assert len(lines) == len(jobs)
    assert all(name in line for line, (name, *_) in zip(lines, jobs, strict=True))
    assert jobs[0][0] == "cache_intraday.py" and any(j[:2] == ("venue.py", "replay") for j in jobs)
    assert all(job[0] != "forward.py" and "issue" not in job for job in jobs)
    assert "{panel}" in output and "{run}" in output
    assert output.index("audit_warning.py") < output.index("reserve.py") < output.index("audit_reserve.py")
    tape_audit = next(n for n, job in enumerate(jobs) if job[:2] == ("tape.py", "audit"))
    assert tape_audit < len(jobs) - 1 and jobs[-1][0] == "quality.py"
    assert "--download" in output.splitlines()[0] and output.count("--download") == 1
    assert "--extensions" in output.splitlines()[0]
    assert "quality.py" in output.splitlines()[-1]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("extensions", [False, True])
def test_replay_binds_a_single_new_panel_and_never_fetches_without_flag(tmp_path, monkeypatch, extensions):
    calls = []
    outputs = []
    root = tmp_path / "private"
    # Historical panels in the parent must never be selected.
    (root / "stale" / "panel").mkdir(parents=True)

    def collect(command, *, cwd, check):
        assert cwd == runner.ROOT and command[1] == "-I" and check is False
        assert "--download" not in command and "download" not in command
        name = Path(command[2]).name
        calls.append(name)
        if name == "cache_intraday.py":
            assert ("--extensions" in command) == extensions
        if name == "run_intraday.py" and command[3] == "run":
            assert command[command.index("--native") + 1] == str(tmp_path / "test.so")
            outputs.append(Path(command[command.index("--out") + 1]) / "fresh")
            (outputs[-1] / "panel").mkdir(parents=True)
        if name == "run_intraday.py" and command[3] == "audit":
            assert command[4] == str(outputs[-1])
        if name == "audit_warning.py":
            assert "--refit" in command
        if "--panel" in command:
            assert command[command.index("--panel") + 1] == str(outputs[-1] / "panel")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", collect)
    args = [*run_args(tmp_path), "--native", str(tmp_path / "test.so")]
    if extensions:
        args.append("--extensions")
    assert runner.main(args) == runner.main(args) == 0
    assert len(outputs) == 2 and outputs[0] != outputs[1]
    assert "forward.py" not in calls
    assert calls.count("cache_intraday.py") == calls.count("point_loss.py") == 2
    assert calls.count("observation_schedule.py") == 2
    if extensions:
        for name in (
            "pairing",
            "audit_pairing",
            "audit_schedule",
            "replication",
            "influence",
            "early_warning",
            "audit_warning",
            "reserve",
            "audit_reserve",
            "quality",
            "sampling",
            "constraint",
            "venue",
            "universe",
            "quotes",
        ):
            assert calls.count(name + ".py") == 2
        assert calls.count("depth.py") == calls.count("tape.py") == 4
    else:
        assert len(calls) == 12


def test_download_failure_cannot_advance_to_estimation(tmp_path, monkeypatch):
    calls = []

    def fail(cmd, **kwargs):
        calls.append(cmd)
        return SimpleNamespace(returncode=5)

    monkeypatch.setattr(runner.subprocess, "run", fail)
    assert runner.main([*run_args(tmp_path), "--download", "--extensions"]) == 1
    assert len(calls) == 1 and Path(calls[0][2]).name == "cache_intraday.py" and "--download" in calls[0]


@pytest.mark.parametrize("panels", [0, 2])
def test_missing_or_ambiguous_panel_cannot_be_audited(tmp_path, monkeypatch, panels):
    def fake(cmd, **kwargs):
        if Path(cmd[2]).name == "cache_intraday.py":
            return SimpleNamespace(returncode=0)
        for i in range(panels):
            (Path(cmd[cmd.index("--out") + 1]) / str(i) / "panel").mkdir(parents=True)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", fake)
    with pytest.raises(ValueError, match="exactly one"):
        runner.main(run_args(tmp_path))


@pytest.mark.parametrize("flag", ["--out", "--cache"])
def test_no_raw_inputs_or_panels_in_the_public_research_tree(tmp_path, flag, monkeypatch):
    monkeypatch.setattr(runner.subprocess, "run", forbid)
    with pytest.raises(ValueError, match="private"):
        runner.main([*run_args(tmp_path), flag, str(runner.ROOT / "research" / "intraday" / "bad")])
