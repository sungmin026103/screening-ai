"""검색식 작성(PRESS 2015): DB별 문법, 점검 규칙, 철자 변이, 화면(헤드리스)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import projects
import search_builder as S

CS = [S.Concept("Unloading", "P", ["Hindlimb Suspension"], ["hindlimb unloading", "tail suspension", "microgravity"]),
      S.Concept("Polyphenols", "I", ["Polyphenols"], ["polyphenol*", "resveratrol", "quercetin"])]


def test_db_syntax():
    q = {db: S.build_query(CS, db, S.Limits(2000, 2026, True, True)) for db in S.DBS}
    assert q["PubMed"].startswith('("Hindlimb Suspension"[Mesh] OR "hindlimb unloading"[tiab]')
    assert ' NOT ("Humans"[Mesh] NOT "Animals"[Mesh])' in q["PubMed"] and 'english[la]' in q["PubMed"]
    assert "'hindlimb suspension'/exp" in q["Embase"] and "'tail suspension':ti,ab,kw" in q["Embase"]
    assert q["Scopus"].startswith('TITLE-ABS-KEY("hindlimb unloading"') and "PUBYEAR > 1999" in q["Scopus"]
    assert q["Web of Science"].startswith("TS=(") and "PY=(2000-2026)" in q["Web of Science"]
    assert q["OpenAlex"] == "hindlimb unloading polyphenol"


def test_press_flags_common_errors():
    bad = {r["PRESS 요소"]: r["판정"] for r in S.press_check("obesity AND (mice OR rats AND astaxanthin)", "PubMed")}
    assert bad["2 Boolean·근접 연산자"] == S.FAIL and bad["3 주제어"] == S.FAIL and bad["4 자유어"] == S.FAIL
    assert S.press_check('("a"[tiab] OR b[tiab]', "PubMed")[1]["판정"] == S.FAIL          # 괄호 짝
    good = S.press_check(S.build_query(CS, "PubMed"), "PubMed", CS)
    assert all(r["판정"] != S.FAIL for r in good)


def test_spelling_and_truncation():
    assert S.spelling_variants("tumour") == ["tumor"] and S.spelling_variants("oedema") == ["edema"]
    assert S.spelling_variants("randomised") == ["randomized"] and S.spelling_variants("flour") == []
    assert S.truncation_hint("carotenoids") == "carotenoid*" and S.truncation_hint("mice") is None


def test_mesh_lookup_offline():
    import json
    calls = []

    def tr(url, params):
        calls.append(url)
        if "esearch" in url:
            return json.dumps({"esearchresult": {"idlist": ["1"]}}).encode()
        return json.dumps({"result": {"uids": ["1"], "1": {"ds_meshterms": ["Hindlimb Suspension"]}}}).encode()
    assert S.mesh_lookup("hindlimb unloading", tr) == ["Hindlimb Suspension"] and len(calls) == 2
    assert S.mesh_lookup("x", lambda u, p: (_ for _ in ()).throw(OSError())) == []


def test_search_page_renders(tmp_path, monkeypatch):
    monkeypatch.setattr(projects, "PROJECTS_DIR", tmp_path / "projects")
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=120)
    at.session_state["active_project"] = projects.create_project("s")["slug"]
    at.session_state["nav"] = "search"
    at.run()
    assert not at.exception
    at.text_area(key="sb_t0").set_value("hindlimb unloading\ntumours").run()
    at.text_area(key="sb_t1").set_value("polyphenols\nresveratrol").run()
    assert not at.exception
    assert any("[tiab]" in c.value for c in at.code)
    assert any("PRESS 요소" in df.value.columns for df in at.dataframe)


def test_suggestions_and_send_to_feasibility(tmp_path, monkeypatch):
    monkeypatch.setattr(projects, "PROJECTS_DIR", tmp_path / "projects")
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=120)
    slug = projects.create_project("s")["slug"]
    at.session_state["active_project"] = slug
    at.session_state["nav"] = "search"
    at.run()
    at.text_area(key="sb_t0").set_value("tumours").run()
    at.button(key="sb_s0").click().run()
    assert "tumors" in at.text_area(key="sb_t0").value
    next(b for b in at.button if "가능성 예측" in b.label).click().run()
    assert not at.exception
    fz = at.session_state[f"fz:{slug}:state"]
    assert "[tiab]" in fz["inputs"]["q_pubmed"] and fz["inputs"]["q_openalex"]
