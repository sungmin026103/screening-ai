"""주소로 화면 열기, 프로젝트 간 섞임 방지, AI 판정·PRISMA·내보내기 화면."""
import io
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import ai_screening as A
import export_bundle
import projects
from feasibility import llm_local as LL

APP = str(Path(__file__).resolve().parents[2] / "app.py")
PICO = {"population": "Mice", "intervention": "Astaxanthin", "comparator": "", "outcome": "", "exclusion_criteria": "Reviews"}
RECS = pd.DataFrame({"title": ["T1", "T2", "T3"], "year": ["2020"] * 3, "doi": [""] * 3, "source": ["a.nbib"] * 3,
                     "abstract": ["Mice were fed astaxanthin for four weeks in this study."] * 2 + [""]})


@pytest.fixture
def slug(tmp_path, monkeypatch):
    monkeypatch.setattr(projects, "PROJECTS_DIR", tmp_path / "projects")
    monkeypatch.setattr(LL, "ollama_available", lambda *a, **k: False)
    s = projects.create_project("A")["slug"]
    projects.save_records(s, RECS)
    projects.save_pico(s, PICO)
    projects.save_project_state(s, "import_stats", {"before": 5, "after": 3, "removed": 2, "by_source": {"a.nbib": 5}})
    return s


def _open(p, v):
    at = AppTest.from_file(APP, default_timeout=180)
    at.query_params["p"], at.query_params["v"] = p, v
    at.run()
    assert not at.exception, at.exception
    return at


def test_url_opens_project_and_view_and_follows_navigation(slug):
    at = _open(slug, "pico")
    assert at.session_state["active_project"] == slug and at.session_state["nav"] == "pico"
    at.button(key="nav_prisma").click().run()
    assert not at.exception and at.query_params["v"] in ("prisma", ["prisma"])
    at.query_params["v"] = "import"                                # 브라우저 뒤로 가기
    at.run()
    assert at.session_state["nav"] == "import"
    at.button(key="back_projects").click().run()
    assert at.session_state["active_project"] is None and not at.query_params


@pytest.mark.parametrize("p,v", [("없는-프로젝트", "meta"), ("../..", "meta")])
def test_unknown_project_in_url_shows_landing(slug, p, v):
    assert _open(p, v).session_state["active_project"] is None


def test_unknown_view_falls_back_to_dashboard(slug):
    assert _open(slug, "zzz").session_state["nav"] == "dashboard"


def test_search_terms_do_not_leak_into_another_project(slug):
    b = projects.create_project("B")["slug"]
    at = _open(slug, "search")
    at.text_area(key="sb_t0").set_value("only in A").run()
    assert "only in A" in str(projects.load_project_state(slug, "search_builder"))
    at.query_params["p"] = b
    at.run()
    assert not at.exception and at.text_area(key="sb_t0").value == ""
    assert "only in A" not in str(projects.load_project_state(b, "search_builder"))


def test_ai_screen_asks_to_install_when_ollama_missing(slug):
    at = _open(slug, "ai_screen")
    assert any("Ollama" in m.value for m in at.markdown) and at.button(key="ais_retry")


def test_ai_results_feed_prisma_and_export(slug):
    ok = {"population": {"answer": "yes", "quote": "Mice were fed"}, "intervention": {"answer": "yes", "quote": "astaxanthin"}}
    no = {"population": {"answer": "no", "quote": "Mice were fed"}}
    st_ = A.run(RECS, PICO, "m", None, ask=lambda p, *a, **k: {"answer": "no"} if "QUESTION:" in p else ok if "TITLE: T1" in p else no)
    projects.save_project_state(slug, A.STATE_KEY, st_)
    at = _open(slug, "ai_screen")
    assert [m.value for m in at.metric] == ["1편", "1편", "1편", "0편"]
    assert at.button(key="nav_ai_screen").label.endswith("✓")
    at.button(key="nav_prisma").click().run()
    at.number_input(key="pr_not_retrieved").set_value(0).run()
    assert not at.exception and projects.load_project_state(slug, "prisma")["not_retrieved"] == 0
    at.button(key="nav_export").click().run()
    at.button(key="ex_build").click().run()
    assert not at.exception and not at.error
    names = zipfile.ZipFile(io.BytesIO(at.session_state["_bundle_zip"])).namelist()
    assert {"02_Screening/AI_Decisions.xlsx", "03_PRISMA/PRISMA_2020_flow.pdf", "01_Search/search_strategies.txt"} - set(names) \
        <= {"01_Search/search_strategies.txt"}


def test_meta_file_survives_reload_and_exports(slug):
    from tests.app.test_meta_tabs import _wb
    xl = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    projects.save_project_state(slug, "meta_files", [("extract.xlsx", xl, _wb())])
    at = _open(slug, "meta")                                       # 파일을 다시 올리지 않아도 분석이 나온다
    assert any(t.label == "🌲 Forest plot" for t in at.tabs)
    ss = at.session_state
    assert ss["_bundle_meta"]["results"] and ss["_bundle_methods"][:2] == b"PK" and ss["_s2_docx"][:2] == b"PK"


def test_one_failed_item_does_not_block_the_zip():
    def bad():
        raise RuntimeError("x")
    data, failed = export_bundle.build([{"name": "a", "make": bad}, {"name": "b", "make": lambda: {"b.txt": b"1"}}])
    assert zipfile.ZipFile(io.BytesIO(data)).namelist() == ["b.txt"] and len(failed) == 1


def test_installed_version_and_setup_notice(tmp_path, monkeypatch):
    """PC 설치판에만 있는 VERSION.txt·update.json이 있을 때도 화면이 뜬다."""
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    root = Path(__file__).resolve().parents[2]
    real_exists, real_read = Path.exists, Path.read_text
    monkeypatch.setattr(Path, "exists", lambda self, **k: self == root / "VERSION.txt" or real_exists(self, **k))
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: "37.99" if self == root / "VERSION.txt" else real_read(self, *a, **k))
    monkeypatch.setenv("SRSTUDIO_PROJECTS_DIR", str(tmp_path / "projects"))
    (tmp_path / "update.json").write_text('{"new": "38.1"}')
    at = AppTest.from_file(str(root / "app.py"), default_timeout=120).run()
    assert not at.exception, at.exception
    assert any("37.99" in c.value for c in at.caption) and any("38.1" in i.value for i in at.info)
