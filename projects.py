from __future__ import annotations

import os
import re
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

from utils import load_json, save_json

ROOT = Path(__file__).resolve().parents[0]
# Windows 설치판은 설치 폴더 밖(사용자 폴더)에 저장해 업데이트·제거 때 데이터가 지워지지 않게 한다(windows/launcher.py)
PROJECTS_DIR = Path(os.environ.get("SRSTUDIO_PROJECTS_DIR") or ROOT / "data" / "projects")


def slugify(name: str) -> str:
    slug = re.sub(r"[^0-9A-Za-z가-힣_-]+", "-", name.strip()).strip("-")
    return slug or "project"


def project_exists(slug: str) -> bool:
    return (PROJECTS_DIR / slug).is_dir()


def list_projects() -> list[dict]:
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    items = []
    for path in PROJECTS_DIR.iterdir():
        if path.is_dir() and not path.name.startswith("."):          # .trash = 휴지통
            meta = load_json(path / "project.json", {"name": path.name})
            meta["slug"] = path.name
            items.append(meta)
    return sorted(items, key=lambda x: x.get("updated_at", ""), reverse=True)


def create_project(name: str) -> dict:
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("프로젝트 이름을 입력해주세요.")

    slug = slugify(clean_name)
    path = PROJECTS_DIR / slug
    if path.exists():
        raise ValueError("같은 이름의 프로젝트가 이미 있습니다. 다른 이름을 사용해주세요.")

    path.mkdir(parents=True, exist_ok=False)
    now = datetime.now().isoformat(timespec="seconds")
    meta = {"name": clean_name, "slug": slug, "created_at": now, "updated_at": now}
    save_json(path / "project.json", meta)
    return meta


def rename_project(slug: str, new_name: str) -> dict:
    clean_name = new_name.strip()
    if not clean_name:
        raise ValueError("새 프로젝트 이름을 입력해주세요.")

    old_path = PROJECTS_DIR / slug
    if not old_path.exists():
        raise FileNotFoundError("프로젝트를 찾을 수 없습니다.")

    new_slug = slugify(clean_name)
    new_path = PROJECTS_DIR / new_slug
    if new_slug != slug and new_path.exists():
        raise ValueError("같은 이름의 프로젝트가 이미 있습니다. 다른 이름을 사용해주세요.")

    meta = load_json(old_path / "project.json", {"name": slug, "slug": slug})
    if new_slug != slug:
        old_path.rename(new_path)
    else:
        new_path = old_path

    meta["name"] = clean_name
    meta["slug"] = new_slug
    meta["updated_at"] = datetime.now().isoformat(timespec="seconds")
    save_json(new_path / "project.json", meta)
    return meta


def delete_project(slug: str) -> None:
    path = PROJECTS_DIR / slug
    if not path.exists():
        raise FileNotFoundError("프로젝트를 찾을 수 없습니다.")
    trash = PROJECTS_DIR / ".trash"
    trash.mkdir(parents=True, exist_ok=True)
    shutil.move(str(path), str(trash / f"{slug}~{datetime.now():%Y%m%d%H%M%S%f}"))


def list_trash() -> list[dict]:
    """휴지통: 최근에 지운 것부터."""
    out = []
    for p in (PROJECTS_DIR / ".trash").glob("*~*"):
        out.append({"id": p.name, "name": load_json(p / "project.json", {}).get("name", p.name.rsplit("~", 1)[0]),
                    "deleted_at": p.name.rsplit("~", 1)[1]})
    return sorted(out, key=lambda x: x["deleted_at"], reverse=True)


def _trash_path(item_id: str) -> Path:
    if item_id not in {t["id"] for t in list_trash()}:
        raise FileNotFoundError("휴지통에 없는 프로젝트입니다.")
    return PROJECTS_DIR / ".trash" / item_id


def _free_slug(slug: str) -> str:
    out, n = slug, 2
    while (PROJECTS_DIR / out).exists():
        out, n = f"{slug}-{n}", n + 1
    return out


def _adopt(src: Path, slug: str) -> str:
    """폴더를 프로젝트로 들인다. 같은 이름이 있으면 뒤에 -2, -3을 붙인다."""
    new = _free_slug(slug)
    shutil.move(str(src), str(PROJECTS_DIR / new))
    meta = load_json(PROJECTS_DIR / new / "project.json", {"name": slug})
    if new != slug:
        meta["name"] = f"{meta.get('name', slug)} ({new.rsplit('-', 1)[1]})"
    meta["slug"] = new
    save_json(PROJECTS_DIR / new / "project.json", meta)
    return new


def restore_project(item_id: str) -> str:
    return _adopt(_trash_path(item_id), item_id.rsplit("~", 1)[0])


def purge_project(item_id: str) -> None:
    shutil.rmtree(_trash_path(item_id))


def backup_project(slug: str) -> bytes:
    """프로젝트 폴더 전체를 zip으로."""
    import io
    import zipfile
    root, buf = PROJECTS_DIR / slug, io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(root.rglob("*")):
            if f.is_file():
                z.write(f, f"{slug}/{f.relative_to(root).as_posix()}")
    return buf.getvalue()


def can_restore_backup() -> bool:
    """백업에는 pickle이 들어 있어 남이 만든 파일을 열면 위험하다. 내 PC에서 도는 설치판에서만 허용한다."""
    return bool(os.environ.get("SRSTUDIO_PROJECTS_DIR"))


def restore_backup(data: bytes, max_bytes: int = 4_000_000_000) -> str:
    import io
    import tempfile
    import zipfile
    from pathlib import PurePosixPath
    if not can_restore_backup():
        raise PermissionError("백업 되돌리기는 PC 설치판에서만 됩니다.")
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise ValueError("SR Studio 백업 파일이 아닙니다.") from exc
    names = [PurePosixPath(n) for n in z.namelist() if not n.endswith("/")]
    tops = {n.parts[0] for n in names if n.parts}
    if len(tops) != 1 or not any(n.parts[1:] == ("project.json",) for n in names):
        raise ValueError("SR Studio 백업 파일이 아닙니다.")
    slug = tops.pop()
    if slug != slugify(slug) or any(n.is_absolute() or ".." in n.parts or "\\" in str(n) or ":" in str(n) for n in names) \
            or sum(i.file_size for i in z.infolist()) > max_bytes:
        raise ValueError("백업 파일의 내용이 올바르지 않습니다.")
    with tempfile.TemporaryDirectory(dir=PROJECTS_DIR, prefix=".restore-") as tmp:
        z.extractall(tmp)
        return _adopt(Path(tmp) / slug, slug)


def project_path(slug: str) -> Path:
    path = PROJECTS_DIR / slug
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_records(slug: str, df: pd.DataFrame) -> None:
    path = project_path(slug)
    df.to_pickle(path / "records.pkl")
    meta = load_json(path / "project.json", {"name": slug, "slug": slug})
    meta["updated_at"] = datetime.now().isoformat(timespec="seconds")
    meta["records"] = int(len(df))
    save_json(path / "project.json", meta)


def load_records(slug: str) -> pd.DataFrame:
    file = project_path(slug) / "records.pkl"
    return pd.read_pickle(file) if file.exists() else pd.DataFrame()


def save_pico(slug: str, pico: dict) -> None:
    save_json(project_path(slug) / "pico.json", pico)
    touch_project(slug)


def load_pico(slug: str) -> dict:
    return load_json(project_path(slug) / "pico.json", {
        "population": "", "intervention": "", "comparator": "", "outcome": "", "exclusion_criteria": "",
    })


def touch_project(slug: str, **fields) -> None:
    """Update project metadata and modified time."""
    path = project_path(slug)
    meta = load_json(path / "project.json", {"name": slug, "slug": slug})
    meta.update(fields)
    meta["updated_at"] = datetime.now().isoformat(timespec="seconds")
    save_json(path / "project.json", meta)


def save_project_state(slug: str, key: str, value) -> None:
    """Persist a Python object that belongs to one project."""
    import os
    import pickle
    import tempfile
    path = project_path(slug) / "state"
    path.mkdir(parents=True, exist_ok=True)
    # atomic: write a temp file in the same directory, then os.replace (a crash or a pickling error
    # never leaves a truncated <key>.pkl behind)
    fd, tmp = tempfile.mkstemp(prefix=f".{key}.", suffix=".tmp", dir=path)
    try:
        with os.fdopen(fd, "wb") as fh:
            pickle.dump(value, fh, protocol=pickle.HIGHEST_PROTOCOL)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path / f"{key}.pkl")
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    touch_project(slug)


def load_project_state(slug: str, key: str, default=None):
    import pickle
    file = project_path(slug) / "state" / f"{key}.pkl"
    if not file.exists():
        return default
    try:
        with open(file, "rb") as fh:
            return pickle.load(fh)
    except Exception:
        return default


def project_progress(slug: str) -> dict:
    """Return simple, evidence-based workflow completion flags."""
    path = project_path(slug)
    records = load_records(slug)
    pico = load_pico(slug)
    screening = load_project_state(slug, "screening_result")
    meta_done = bool(load_project_state(slug, "meta_done", False))
    flags = {
        "import": not records.empty,
        "pico": any(str(v).strip() for v in pico.values()),
        "screen": screening is not None,
        "meta": meta_done,
    }
    completed = sum(flags.values())
    return {"flags": flags, "percent": int(round(completed / len(flags) * 100))}
