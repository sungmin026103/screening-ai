"""PRISMA 수 계산, 휴지통·백업, 내장 글꼴."""
import io
import re
import zipfile
from pathlib import Path

import pandas as pd
import pytest

import prisma_flow as P
import prisma_page
import projects

ROOT = Path(__file__).resolve().parents[1]
AUTO = {"identified": 100, "sources": {"PubMed": 60, "Embase": 40}, "duplicates": 20, "screened": 80, "excluded_ai": 50, "excluded_human": 5}


def test_numbers_flow_through():
    n = P.compute(AUTO, {"excluded_more": 5, "not_retrieved": 2, "reasons": "Wrong population: 6\n메모\nNo data: n=4"})
    assert (n["excluded"], n["sought"], n["assessed"], n["included_reports"], n["included_studies"]) == (60, 20, 18, 8, 8)
    assert P.problems(n) == []
    out = P.export(n)
    assert out["PRISMA_2020_flow.png"][:4] == b"\x89PNG" and out["PRISMA_2020_flow.pdf"][:4] == b"%PDF"
    svg = out["PRISMA_2020_flow.svg"].decode()
    assert "Records screened (n = 80)" in svg and "by automation tool (n = 50)" in svg


def test_unknown_stays_unknown_and_conflicts_are_reported():
    n = P.compute({"screened": 80}, {})
    assert n["excluded"] is None and n["included_studies"] is None
    assert "n = ?" in P.export(n)["PRISMA_2020_flow.svg"].decode()
    assert P.problems(P.compute({**AUTO, "screened": 70}, {}))
    assert any("음수" in p for p in P.problems(P.compute(AUTO, {"excluded_more": 90})))


def test_auto_numbers_without_records():
    a = prisma_page.auto_numbers(pd.DataFrame(), None, None)
    assert a["identified"] is None and a["screened"] is None


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(projects, "PROJECTS_DIR", tmp_path / "projects")
    return projects.PROJECTS_DIR


def test_trash_restore_and_purge(home):
    slug = projects.create_project("우주 식품")["slug"]
    projects.save_pico(slug, {"population": "rats"})
    projects.delete_project(slug)
    assert projects.list_projects() == [] and projects.list_trash()[0]["name"] == "우주 식품"
    projects.create_project("우주 식품")                           # 같은 이름이 이미 있으면 새 이름으로
    back = projects.restore_project(projects.list_trash()[0]["id"])
    assert back == slug + "-2" and projects.load_pico(back)["population"] == "rats"
    projects.delete_project(back)
    projects.purge_project(projects.list_trash()[0]["id"])
    assert projects.list_trash() == [] and len(projects.list_projects()) == 1
    with pytest.raises(FileNotFoundError):
        projects.purge_project("../우주-식품")


def test_backup_roundtrip_only_on_desktop(home, monkeypatch):
    slug = projects.create_project("A")["slug"]
    projects.save_project_state(slug, "x", {"v": 1})
    data = projects.backup_project(slug)
    monkeypatch.delenv("SRSTUDIO_PROJECTS_DIR", raising=False)
    with pytest.raises(PermissionError):
        projects.restore_backup(data)
    monkeypatch.setenv("SRSTUDIO_PROJECTS_DIR", str(home))
    assert projects.load_project_state(projects.restore_backup(data), "x") == {"v": 1}
    for bad in ("../evil.txt", "A/../../evil.txt", "C:/evil"):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("A/project.json", "{}")
            z.writestr(bad, "x")
        with pytest.raises(ValueError):
            projects.restore_backup(buf.getvalue())
    with pytest.raises(ValueError):
        projects.restore_backup(b"not a zip")
    assert {p["slug"] for p in projects.list_projects()} == {"A", "A-2"}


def test_fonts_are_bundled():
    import styles
    assert "https://" not in "".join(re.findall(r"@import[^;]+;|url\([^)]+\)", styles.CSS))
    for f in re.findall(r"app/static/(fonts/[^']+)", styles.CSS):
        assert (ROOT / "static" / f).stat().st_size > 10_000
    assert "enableStaticServing = true" in (ROOT / ".streamlit/config.toml").read_text(encoding="utf-8")
