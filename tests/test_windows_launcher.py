"""Windows 설치판 실행기: 자동 종료 판단, 데이터 저장 위치, 서버 켜기·끄기(운영체제 무관 부분)."""
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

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


@pytest.fixture
def installed(tmp_path, monkeypatch):
    """설치 폴더 흉내(app, 버전 1.2)와 새 버전을 올리는 함수."""
    monkeypatch.setenv("SRSTUDIO_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("SRSTUDIO_NO_UPDATE", raising=False)
    monkeypatch.setenv("SRSTUDIO_UPDATE_URL", (tmp_path / "web").as_uri())
    (tmp_path / "home").mkdir()
    (tmp_path / "web").mkdir()
    L = _load()
    L.APP = tmp_path / "inst" / "app"
    L.APP.mkdir(parents=True)
    for name, text in {"VERSION.txt": "1.2\r\n", "ENV.txt": "e1\r\n", "app.py": "old"}.items():
        (L.APP / name).write_text(text)

    def publish(version="1.10", env="e1", sha=None, files=None):
        b = io.BytesIO()
        with zipfile.ZipFile(b, "w") as z:
            for n, t in (files or {"app.py": "new", "windows/launcher.py": "x", "VERSION.txt": version}).items():
                z.writestr(n, t)
        (tmp_path / "web/app.zip").write_bytes(b.getvalue())
        info = {"version": version, "env": env, "sha256": sha or hashlib.sha256(b.getvalue()).hexdigest()}
        (tmp_path / "web/latest.json").write_text(json.dumps(info))
    return L, publish


def test_update_replaces_the_app_and_can_be_rolled_back(installed):
    L, publish = installed
    publish()                                                    # 1.10 > 1.2 (글자가 아니라 숫자로 비교)
    said = []
    assert L.update(said.append) and (L.APP / "app.py").read_text() == "new" and "1.10" in said[0]
    assert not L.update()                                        # 이미 최신
    L.rollback()
    assert (L.APP / "app.py").read_text() == "old"
    assert not L.update() and (L.APP / "app.py").read_text() == "old"        # 켜지지 않은 버전은 다시 받지 않는다
    publish("1.11")
    assert L.update()                                            # 그다음 버전은 받는다


@pytest.mark.parametrize("kw", [{"version": "1.1"}, {"sha": "0" * 64}, {"files": {"app.py": "new"}}, {"files": {"../evil.txt": "x"}}])
def test_bad_or_old_update_changes_nothing(installed, kw):
    L, publish = installed
    publish(**kw)
    assert not L.update() and (L.APP / "app.py").read_text() == "old" and not (L.APP.parent / "evil.txt").exists()


def test_offline_or_new_packages_keep_the_current_version(installed):
    L, publish = installed
    assert not L.update()                                        # 받을 곳이 없음(인터넷 끊김)
    publish(env="e2")                                            # 패키지가 바뀐 버전 → 설치 파일 안내만
    assert not L.update() and json.loads(L.NOTE.read_text()) == {"new": "1.10"} and (L.APP / "app.py").read_text() == "old"
