"""Windows 설치판 실행기 — 바로가기를 더블클릭하면 이 파일이 pythonw.exe로 실행된다.

  launcher.py          서버를 켜고(이미 켜져 있으면 그대로) 앱 창을 연다
  launcher.py --serve  Streamlit 서버(위에서 숨은 프로세스로 띄움)
  launcher.py --stop   서버 종료(설치·제거 프로그램이 부름)

- 127.0.0.1로만 열어 다른 PC에서 접속할 수 없고, Streamlit 사용 통계 전송도 끈다.
- 프로젝트는 %USERPROFILE%\\SR Studio\\projects 에 저장한다. 설치 폴더 밖이라 업데이트·제거해도 남는다.
- 켤 때 새 버전이 있으면 앱 코드(app.zip, 몇 MB)만 받아 app 폴더를 바꾼다. 실패하면 이전 버전으로 켠다.
  Python 패키지까지 바뀐 버전은 설치 파일이 필요하므로 화면에 알리기만 한다(app.py가 update.json을 읽는다).
- 창을 모두 닫고 IDLE초가 지나면 서버가 스스로 꺼진다. 백그라운드 작업(jobs.py)이 돌고 있으면 끝날 때까지 기다린다.
"""
from __future__ import annotations

import hashlib
import http.server
import io
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
import zipfile
from pathlib import Path

APP = Path(__file__).resolve().parents[1]                       # <설치>\app
HOME = Path(os.environ.get("SRSTUDIO_HOME") or Path.home() / "SR Studio")
STATE, LOG = HOME / "run.json", HOME / "srstudio.log"
IDLE = float(os.environ.get("SRSTUDIO_IDLE_SECONDS", "120"))
START_LIMIT = 180                                               # 첫 실행은 백신 검사 때문에 느릴 수 있다
UPDATE_URL = os.environ.get("SRSTUDIO_UPDATE_URL", "https://github.com/sungmin026103/screening-ai/releases/download/windows")
NOTE = HOME / "update.json"                                     # {"new": 설치 파일이 필요한 버전} 또는 {"bad": 켜지지 않은 버전}
TELL_LIMIT = 30                                                 # 시작 화면이 결과를 받아 갈 때까지 기다리는 시간

SPLASH = """<!doctype html><meta charset="utf-8"><title>SR Studio</title>
<style>body{margin:0;height:100vh;display:grid;place-content:center;text-align:center;background:#EDF0EF;color:#0E1A1C;
font:16px 'Malgun Gothic',sans-serif}h1{font-size:26px;margin:0 0 8px}p{margin:0;color:#4a5558;max-width:34em}</style>
<h1>SR Studio</h1><p id="m">시작하는 중입니다. 처음 실행할 때는 1분쯤 걸릴 수 있습니다.</p>
<script>const t=setInterval(async()=>{try{const s=await(await fetch('/status')).json();
if(s.note)document.getElementById('m').textContent=s.note;
if(s.url){clearInterval(t);location.replace(s.url)}
if(s.error){clearInterval(t);document.getElementById('m').textContent=s.error}}catch(e){}},500)</script>"""


def healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=2) as r:
            return r.read().strip() == b"ok"
    except OSError:
        return False


def read_state() -> dict:
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def server_env() -> dict:
    env = dict(os.environ, PYTHONUTF8="1", SRSTUDIO_PROJECTS_DIR=str(HOME / "projects"))
    tess = APP.parent / "tesseract"
    if tess.is_dir():
        env["PATH"] = f"{tess}{os.pathsep}{env.get('PATH', '')}"
        env["TESSDATA_PREFIX"] = str(tess / "tessdata")
    return env


def open_window(url: str) -> None:
    """Edge가 있으면 주소창 없는 앱 창으로, 없으면 기본 브라우저로 연다."""
    for base in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        exe = Path(os.environ.get(base, "")) / "Microsoft/Edge/Application/msedge.exe"
        if os.environ.get(base) and exe.exists():
            subprocess.Popen([str(exe), f"--app={url}", "--no-first-run"])
            return
    webbrowser.open(url)


# --- 서버 ---------------------------------------------------------------
def should_exit(connected: bool, seen: bool, idle: float, busy: bool, limit: float) -> bool:
    """창이 한 번이라도 연결된 뒤, 연결도 작업도 없는 시간이 limit초를 넘으면 끈다."""
    return seen and not connected and not busy and idle >= limit


def jobs_running() -> bool:
    mod = sys.modules.get("jobs")
    return bool(mod) and any(j.status == "running" for j in list(mod._JOBS.values()))


def watchdog(step: float = 2.0) -> None:
    from streamlit.runtime import Runtime, RuntimeState
    seen, idle = False, 0.0
    while True:
        time.sleep(step)                                        # 횟수로 재므로 절전 시간은 세지 않는다
        connected = Runtime.exists() and Runtime.instance().state == RuntimeState.ONE_OR_MORE_SESSIONS_CONNECTED
        busy = jobs_running()
        seen = seen or connected
        idle = 0.0 if connected or busy else idle + step
        if should_exit(connected, seen, idle, busy, IDLE):
            STATE.unlink(missing_ok=True)
            os._exit(0)


def serve(port: int) -> None:
    sys.stdout = sys.stderr = open(LOG, "w", encoding="utf-8", buffering=1)      # pythonw에는 콘솔이 없다
    os.chdir(APP)
    from streamlit.web import cli                               # 스레드보다 먼저: 동시에 import하면 교착된다
    threading.Thread(target=watchdog, daemon=True).start()
    sys.argv = ["streamlit", "run", str(APP / "app.py"), "--server.address=127.0.0.1", f"--server.port={port}",
                "--server.headless=true", "--server.fileWatcherType=none", "--browser.gatherUsageStats=false",
                "--client.toolbarMode=viewer", "--global.developmentMode=false"]
    cli.main()


# --- 업데이트 -------------------------------------------------------------
def _ver(text) -> tuple:
    try:
        return tuple(int(x) for x in str(text).strip().split("."))
    except ValueError:
        return ()


def _fetch(name: str, timeout: float, limit: int) -> bytes:
    with urllib.request.urlopen(f"{UPDATE_URL}/{name}", timeout=timeout) as r:
        data = r.read(limit + 1)
    if len(data) > limit:
        raise ValueError("too large")
    return data


def _note(**kw) -> None:
    NOTE.write_text(json.dumps(kw), encoding="utf-8") if kw else NOTE.unlink(missing_ok=True)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig").strip() if path.exists() else ""


def _move(a: Path, b: Path) -> None:
    for i in range(6):                                          # 백신이 잠깐 잡고 있을 수 있다
        try:
            return os.replace(a, b)
        except OSError:
            if i == 5:
                raise
            time.sleep(0.5)


def swap(new: Path, old: Path) -> None:
    """app → old, new → app. 두 번째가 실패하면 되돌린다."""
    shutil.rmtree(old, ignore_errors=True)
    _move(APP, old)
    try:
        _move(new, APP)
    except OSError:
        _move(old, APP)
        raise


def update(tell=lambda text: None) -> bool:
    """새 버전이 있으면 app 폴더를 바꾼다. 바꿨으면 True. 인터넷이 없거나 무엇이 잘못돼도 지금 버전을 그대로 둔다."""
    try:
        cur = _ver(_read(APP / "VERSION.txt"))
        if not cur or os.environ.get("SRSTUDIO_NO_UPDATE"):
            return False
        bad = json.loads(_read(NOTE) or "{}").get("bad")
        info = json.loads(_fetch("latest.json", 4, 10_000))
        if _ver(info["version"]) <= cur or info["version"] == bad:
            return False
        if info["env"] != _read(APP / "ENV.txt"):               # Python 패키지가 달라진 버전
            _note(new=info["version"])
            return False
        tell(f"새 버전 {info['version']}으로 업데이트하는 중입니다. 잠시만 기다려 주세요.")
        data = _fetch("app.zip", 20, 100_000_000)
        if hashlib.sha256(data).hexdigest() != info["sha256"]:
            return False
        new = APP.parent / "app_new"
        shutil.rmtree(new, ignore_errors=True)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            if any(Path(n).is_absolute() or ".." in Path(n).parts for n in z.namelist()):
                return False
            z.extractall(new)
        if not (new / "app.py").exists() or not (new / "windows/launcher.py").exists() or _read(new / "VERSION.txt") != info["version"]:
            return False
        swap(new, APP.parent / "app_old")
        _note()
        return True
    except Exception:  # noqa: BLE001 - 업데이트 문제로 프로그램이 안 켜지면 안 된다
        return False


def rollback() -> None:
    """새 버전이 켜지지 않으면 이전 버전으로 되돌리고 그 버전은 다시 받지 않는다."""
    bad = _read(APP / "VERSION.txt")
    broken = APP.parent / "app_new"
    shutil.rmtree(broken, ignore_errors=True)
    _move(APP, broken)
    _move(APP.parent / "app_old", APP)
    _note(bad=bad)


# --- 켜기·끄기 -----------------------------------------------------------
def start() -> None:
    (HOME / "projects").mkdir(parents=True, exist_ok=True)
    os.chdir(APP.parent)                                        # 작업 폴더가 app이면 업데이트 때 이름을 바꿀 수 없다
    st = read_state()
    if st and healthy(st["port"]):
        open_window(f"http://127.0.0.1:{st['port']}")
        return
    status: dict = {}
    told = threading.Event()

    class Splash(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            is_status = self.path == "/status"
            body = (json.dumps(status) if is_status else SPLASH).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json" if is_status else "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            if is_status and ("url" in status or "error" in status):
                told.set()

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Splash)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    open_window(f"http://127.0.0.1:{srv.server_port}/")

    def launch(port: int):
        proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--serve", str(port)], cwd=APP,
                                env=server_env(), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        STATE.write_text(json.dumps({"port": port, "pid": proc.pid, "started": time.time()}), encoding="utf-8")
        return proc

    def wait_up(port: int, proc) -> bool:
        t0 = time.time()
        while time.time() - t0 < START_LIMIT:
            if healthy(port):
                return True
            if proc is not None and proc.poll() is not None:
                return False
            time.sleep(0.4)
        return False

    if st and time.time() - st.get("started", 0) < 60:          # 연달아 더블클릭: 먼저 켜지는 서버를 기다린다
        port = st["port"]
        up = wait_up(port, None)
    else:
        port = free_port()
        STATE.write_text(json.dumps({"port": port, "pid": 0, "started": time.time()}), encoding="utf-8")
        updated = update(lambda text: status.update(note=text))
        proc = launch(port)
        up = wait_up(port, proc)
        if not up and updated:
            if proc.poll() is None:
                proc.kill()
                proc.wait(10)
            rollback()
            proc = launch(port)
            up = wait_up(port, proc)
    if up:
        status["url"] = f"http://127.0.0.1:{port}"
    else:
        STATE.unlink(missing_ok=True)
        status["error"] = f"시작하지 못했습니다. 창을 닫고 다시 실행해 보세요. 계속 안 되면 이 기록 파일을 확인하세요: {LOG}"
    told.wait(TELL_LIMIT)
    time.sleep(0.5)


def stop() -> None:
    st = read_state()
    if st and st.get("pid") and healthy(st["port"]):             # 응답할 때만 끈다(다른 프로그램이 pid를 재사용했을 수 있음)
        try:
            os.kill(st["pid"], signal.SIGTERM)
        except OSError:
            pass
        time.sleep(1)
    STATE.unlink(missing_ok=True)


if __name__ == "__main__":
    if "--serve" in sys.argv:
        serve(int(sys.argv[-1]))
    elif "--stop" in sys.argv:
        stop()
    else:
        start()
