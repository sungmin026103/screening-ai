"""Windows 설치판 실행기: 자동 종료 판단, 데이터 저장 위치, 서버 켜기·끄기(운영체제 무관 부분)."""
import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("srstudio_launcher", ROOT / "windows" / "launcher.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_exits_only_after_window_closed_and_jobs_done():
    f = _load().should_exit
    assert f(False, True, 120, False, 120)
    assert not f(False, False, 999, False, 120)      # 아직 창이 연결된 적 없음
    assert not f(True, True, 999, False, 120)        # 창이 열려 있음
    assert not f(False, True, 999, True, 120)        # 백그라운드 작업 중
    assert not f(False, True, 60, False, 120)


def test_projects_dir_follows_environment(tmp_path):
    out = subprocess.run([sys.executable, "-c", "import projects; print(projects.PROJECTS_DIR)"], cwd=ROOT, text=True,
                         capture_output=True, env={**os.environ, "SRSTUDIO_PROJECTS_DIR": str(tmp_path / "p")})
    assert out.stdout.strip() == str(tmp_path / "p")


def test_server_starts_and_stops(tmp_path, monkeypatch):
    monkeypatch.setenv("SRSTUDIO_HOME", str(tmp_path))
    L = _load()
    opened = []
    monkeypatch.setattr(L, "open_window", opened.append)
    monkeypatch.setattr(L, "TELL_LIMIT", 0)
    L.start()
    port = L.read_state()["port"]
    try:
        assert L.healthy(port) and len(opened) == 1
        L.start()                                    # 이미 켜져 있으면 같은 서버로 창만 연다
        assert opened[-1] == f"http://127.0.0.1:{port}" and L.read_state()["port"] == port
    finally:
        L.stop()
    for _ in range(20):
        if not L.healthy(port):
            break
        time.sleep(0.5)
    assert not L.healthy(port) and not L.STATE.exists()
