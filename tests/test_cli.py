"""Tests for the CLI: argument parsing, exit codes, output formats."""

import json

import pytest

from ollama_doctor import cli
from ollama_doctor.checks import FAIL, PASS, WARN, CheckResult


def test_unknown_check_exit_code():
    assert cli.main(["--check", "bogus"]) == 2


def test_quiet_exit_zero(monkeypatch, capsys):
    monkeypatch.setattr(
        cli, "run_checks", lambda ctx, names: [CheckResult("server", PASS, "ok")]
    )
    assert cli.main(["--quiet"]) == 0
    assert capsys.readouterr().out == ""


def test_exit_code_one_on_failure(monkeypatch):
    monkeypatch.setattr(
        cli, "run_checks", lambda ctx, names: [CheckResult("server", FAIL, "down")]
    )
    assert cli.main(["--quiet"]) == 1


def test_json_output(monkeypatch, capsys):
    monkeypatch.setattr(
        cli,
        "run_checks",
        lambda ctx, names: [CheckResult("server", PASS, "ok", data={"version": "1.0"})],
    )
    assert cli.main(["--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload[0]["status"] == PASS
    assert payload[0]["data"]["version"] == "1.0"


def test_text_output_has_icons(monkeypatch, capsys):
    monkeypatch.setattr(cli, "USE_COLOR", False)
    monkeypatch.setattr(
        cli,
        "run_checks",
        lambda ctx, names: [
            CheckResult("server", PASS, "ok"),
            CheckResult("disk", WARN, "low"),
            CheckResult("models", FAIL, "gone"),
        ],
    )
    assert cli.main([]) == 1
    out = capsys.readouterr().out
    assert "✓" in out and "!" in out and "✗" in out
    assert "1 failed, 1 passed, 1 warnings" in out


def test_check_subset(monkeypatch, capsys):
    called = {}

    def fake_run(ctx, names):
        called["names"] = names
        return [CheckResult(n, PASS, "ok") for n in names]

    monkeypatch.setattr(cli, "run_checks", fake_run)
    assert cli.main(["--check", "gpu,disk", "--quiet"]) == 0
    assert called["names"] == ["gpu", "disk"]


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    assert "ollama-doctor" in capsys.readouterr().out