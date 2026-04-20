"""End-to-end CLI test using the fake backend."""

from __future__ import annotations

import json

import pytest
from click.testing import CliRunner

from valtik_rag_poison_detector import cli as cli_module


def test_list_checks():
    runner = CliRunner()
    r = runner.invoke(cli_module.main, ["--list-checks"])
    assert r.exit_code == 0
    assert "RP1" in r.output
    assert "RP6" in r.output


def test_cli_help():
    runner = CliRunner()
    r = runner.invoke(cli_module.main, ["--help"])
    assert r.exit_code == 0
    assert "BACKEND" in r.output
    assert "--api-key" in r.output


def test_cli_end_to_end(monkeypatch, tmp_path, poisoned_corpus):
    """Patch get_backend to return our FakeBackend so CLI exercises the
    full code path without touching a real vector DB."""
    from tests.conftest import FakeBackend

    def fake_get_backend(name, url, api_key=None, **kwargs):
        return FakeBackend(poisoned_corpus, collection="test-col")

    monkeypatch.setattr(cli_module, "get_backend", fake_get_backend)

    report_path = tmp_path / "report.json"
    runner = CliRunner()
    r = runner.invoke(
        cli_module.main,
        [
            "chroma",
            "http://localhost:8000",
            "--json",
            "--output",
            str(report_path),
            "--fail-on",
            "high",
        ],
    )
    assert r.exit_code == 1, r.output
    data = json.loads(r.output)
    assert data["backend"] == "chroma"
    assert data["findings"], "should have poisoned findings"
    severities = {f["severity"] for f in data["findings"]}
    assert "critical" in severities
    assert report_path.exists()
    saved = json.loads(report_path.read_text())
    assert saved["findings"] == data["findings"]


def test_cli_fail_on_respects_threshold(monkeypatch, clean_corpus):
    from tests.conftest import FakeBackend

    def fake_get_backend(name, url, api_key=None, **kwargs):
        return FakeBackend(clean_corpus, collection="clean")

    monkeypatch.setattr(cli_module, "get_backend", fake_get_backend)

    runner = CliRunner()
    r = runner.invoke(
        cli_module.main,
        ["chroma", "http://localhost:8000", "--fail-on", "high"],
    )
    # Clean corpus should exit 0 with fail-on=high
    assert r.exit_code == 0, r.output
