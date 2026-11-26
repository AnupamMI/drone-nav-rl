"""scripts/check_client_env.py: passes on a working env, fails when something is missing."""
import importlib.util
import subprocess
import sys

from envs.config import REPO_ROOT

SCRIPT = REPO_ROOT / "scripts" / "check_client_env.py"


def load():
    spec = importlib.util.spec_from_file_location("check_client_env", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_check_client_env_passes(tmp_path):
    png = tmp_path / "depth.png"
    r = subprocess.run([sys.executable, str(SCRIPT), "--save-depth", str(png)], cwd=tmp_path, capture_output=True,
                       text=True, timeout=180)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "depth    shape (1, 64, 64) dtype float32" in r.stdout and "RESULT: OK" in r.stdout
    assert png.stat().st_size > 0


def test_check_client_env_fails_on_missing_module(monkeypatch, capsys):
    mod = load()
    monkeypatch.setitem(sys.modules, "transforms3d", None)  # makes `import transforms3d` raise ImportError
    assert mod.main([]) == 1
    out = capsys.readouterr().out
    assert "ERROR: cannot import transforms3d" in out and "RESULT: FAILED" in out


def test_git_head_resolves_refs(tmp_path):
    mod = load()
    sha = "781e4340fd1a83d643ae8f874b9ec0172d0a99d3"
    (tmp_path / ".git" / "refs" / "heads").mkdir(parents=True)
    (tmp_path / ".git" / "HEAD").write_text(sha + "\n")
    assert mod.git_head(tmp_path) == sha
    (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (tmp_path / ".git" / "packed-refs").write_text(f"# pack-refs\n{sha} refs/heads/main\n")
    assert mod.git_head(tmp_path) == sha
    (tmp_path / ".git" / "refs" / "heads" / "main").write_text("abc\n")
    assert mod.git_head(tmp_path) == "abc"
    assert mod.git_head(tmp_path / "nope") is None
