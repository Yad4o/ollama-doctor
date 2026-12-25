"""Tests for ollama_doctor.checks — all offline, no real Ollama needed."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from ollama_doctor.checks import (
    FAIL,
    PASS,
    WARN,
    Context,
    check_disk,
    check_gpu,
    check_memory,
    check_models,
    check_modelfiles,
    check_server,
)


# ---------------------------------------------------------------- server


class _FakeOllama(BaseHTTPRequestHandler):
    version_payload = {"version": "0.17.1"}
    fail = False

    def do_GET(self):  # noqa: N802
        if self.fail:
            self.send_error(500)
            return
        body = json.dumps(self.version_payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def fake_server():
    srv = HTTPServer(("127.0.0.1", 0), _FakeOllama)
    _FakeOllama.fail = False
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_server_pass(fake_server):
    result = check_server(Context(host=fake_server))
    assert result.status == PASS
    assert "0.17.1" in result.message


def test_server_fail_no_listener():
    result = check_server(Context(host="http://127.0.0.1:1", timeout=0.5))
    assert result.status == FAIL
    assert result.fix and "ollama serve" in result.fix


def test_server_fail_http_error(fake_server):
    # Restart the same fake server but make it error out.
    srv = HTTPServer(("127.0.0.1", 0), _FakeOllama)
    _FakeOllama.fail = True
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        result = check_server(Context(host=f"http://127.0.0.1:{srv.server_address[1]}"))
        assert result.status == FAIL
    finally:
        _FakeOllama.fail = False
        srv.shutdown()


# ---------------------------------------------------------------- disk


def test_disk_pass(tmp_path):
    result = check_disk(Context(models_dir=tmp_path))
    assert result.status in (PASS, WARN)  # depends on real machine
    assert "free" in result.message


def test_disk_fail_forced(tmp_path):
    ctx = Context(models_dir=tmp_path, disk_fail_bytes=10**18, disk_warn_bytes=10**17)
    result = check_disk(ctx)
    assert result.status == FAIL


def test_disk_warn_forced(tmp_path):
    # free < warn but >= fail  → WARN
    ctx = Context(models_dir=tmp_path, disk_fail_bytes=1, disk_warn_bytes=10**18)
    result = check_disk(ctx)
    assert result.status == WARN


# ---------------------------------------------------------------- modelfiles


def test_modelfiles_no_dir(tmp_path):
    result = check_modelfiles(Context(models_dir=tmp_path / "missing"))
    assert result.status == PASS


def test_modelfiles_all_good(tmp_path):
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"gguf")
    (tmp_path / "Modelfile").write_text(f"FROM {gguf}\nPARAMETER temperature 1\n")
    result = check_modelfiles(Context(models_dir=tmp_path))
    assert result.status == PASS
    assert "1" in result.message


def test_modelfiles_broken_ref(tmp_path):
    (tmp_path / "Modelfile").write_text("FROM ./deleted.gguf\n")
    result = check_modelfiles(Context(models_dir=tmp_path))
    assert result.status == FAIL
    assert "deleted.gguf" in (result.fix or "")


def test_modelfiles_relative_resolves_against_dir(tmp_path):
    (tmp_path / "model.gguf").write_bytes(b"gguf")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "Modelfile").write_text("FROM ./model.gguf\n")
    # models_dir is tmp_path, rglob finds sub/Modelfile; relative FROM resolves
    # against models_dir per implementation — file exists there.
    result = check_modelfiles(Context(models_dir=tmp_path))
    assert result.status == PASS


def test_modelfiles_skips_remote_refs(tmp_path):
    (tmp_path / "Modelfile").write_text("FROM qwen3.5:4b\n")
    result = check_modelfiles(Context(models_dir=tmp_path))
    assert result.status == PASS


def test_modelfiles_ignores_non_modelfiles(tmp_path):
    (tmp_path / "notes.txt").write_text("no FROM here")
    (tmp_path / "README.md").write_text("# docs")
    result = check_modelfiles(Context(models_dir=tmp_path))
    assert result.status == PASS
    assert result.data.get("checked", 0) == 0 or "0 Modelfile" in result.message


# ---------------------------------------------------------------- models / memory (mocked binaries)


def test_models_binary_missing(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda _: None)
    result = check_models(Context())
    assert result.status == WARN


def test_models_parses_list(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda _: "/usr/local/bin/ollama")
    monkeypatch.setattr(
        "ollama_doctor.checks._run",
        lambda cmd, timeout=10.0: (
            "NAME    ID    SIZE    MODIFIED\n"
            "foo    abc    1.9 GB    2 days ago\n"
            "bar    def    512 MB    1 hour ago"
        ),
    )
    result = check_models(Context())
    assert result.status == PASS
    assert result.data["count"] == 2
    assert abs(result.data["total_gb"] - 2.4) < 0.01


def test_models_parses_real_format(monkeypatch):
    # Real `ollama list` pads columns and splits "3.4 GB" into two tokens.
    monkeypatch.setattr("shutil.which", lambda _: "/usr/local/bin/ollama")
    real = (
        "NAME                                  ID              SIZE      MODIFIED     \n"
        "qwen3.5:4b-32k                        f22badc4b483    3.4 GB    2 hours ago     \n"
        "om-distilled:latest                   7f10cf995980    534 MB    3 days ago      "
    )
    monkeypatch.setattr("ollama_doctor.checks._run", lambda cmd, timeout=10.0: real)
    result = check_models(Context())
    assert result.data["count"] == 2
    assert abs(result.data["total_gb"] - (3.4 + 534 / 1024)) < 0.01


def test_models_list_fails(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda _: "/usr/local/bin/ollama")
    monkeypatch.setattr("ollama_doctor.checks._run", lambda cmd, timeout=10.0: None)
    result = check_models(Context())
    assert result.status == FAIL


def test_memory_no_models(monkeypatch):
    monkeypatch.setattr("ollama_doctor.checks._meminfo_available_gb", lambda: 8.0)
    monkeypatch.setattr("shutil.which", lambda _: None)
    result = check_memory(Context())
    assert result.status == PASS


def test_memory_model_too_big(monkeypatch):
    monkeypatch.setattr("ollama_doctor.checks._meminfo_available_gb", lambda: 2.0)
    monkeypatch.setattr("shutil.which", lambda _: "/usr/local/bin/ollama")
    monkeypatch.setattr(
        "ollama_doctor.checks._run",
        lambda cmd, timeout=10.0: "NAME    ID    SIZE\nhuge    abc    8.0 GB",
    )
    result = check_memory(Context())
    assert result.status == FAIL
    assert "huge" in (result.fix or "")


def test_memory_model_fits(monkeypatch):
    monkeypatch.setattr("ollama_doctor.checks._meminfo_available_gb", lambda: 16.0)
    monkeypatch.setattr("shutil.which", lambda _: "/usr/local/bin/ollama")
    monkeypatch.setattr(
        "ollama_doctor.checks._run",
        lambda cmd, timeout=10.0: "NAME    ID    SIZE\nsmall    abc    1.9 GB",
    )
    result = check_memory(Context())
    assert result.status == PASS


# ---------------------------------------------------------------- gpu


def test_gpu_nvidia(monkeypatch):
    monkeypatch.setattr(
        "ollama_doctor.checks._run",
        lambda cmd, timeout=10.0: "NVIDIA GeForce RTX 3060, 12288 MiB" if cmd[0] == "nvidia-smi" else None,
    )
    import platform as _platform

    monkeypatch.setattr(_platform, "system", lambda: "Linux")
    result = check_gpu(Context())
    assert result.status == PASS
    assert "RTX 3060" in result.message


def test_gpu_none(monkeypatch):
    monkeypatch.setattr("ollama_doctor.checks._run", lambda cmd, timeout=10.0: None)
    import platform as _platform

    monkeypatch.setattr(_platform, "system", lambda: "Linux")
    result = check_gpu(Context())
    assert result.status == WARN