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


# ---- 민감도 5개 버전 · Cochrane · 실제 확인 · 부록 (2027-01) ----
LIM = S.Limits(2000, None, study="animal")


def test_versions_narrow_step_by_step():
    q = {v: S.build_query(CS, "PubMed", LIM, ["review"], v) for v in S.VERSIONS}
    assert "[tiab:~3]" in q[1] and "[tw]" in q[1]
    assert all("NOT" not in q[v] and "[dp]" not in q[v] and "Rodentia" not in q[v] for v in (1, 2))      # 민감도 버전엔 제한 없음
    assert '"Rodentia"[Mesh]' in q[3] and "[dp]" in q[3] and q[3].startswith(q[2])
    assert '"Polyphenols"[Majr]' in q[4] and '"Hindlimb Suspension"[Mesh]' in q[4]
    assert '"Hindlimb Suspension"[Majr]' in q[5] and "resveratrol[ti]" in q[5]
    out = CS + [S.Concept("Muscle", "O", [], ["muscle mass"])]
    assert "muscle mass" not in S.build_query(out, "PubMed", None, None, 3)
    q4 = S.build_query(out, "PubMed", None, None, 4)
    assert '"muscle mass"[tiab]' in q4 and "[Majr]" not in q4


def test_syntax_that_silently_loses_records():
    cs = [S.Concept("A", "P", ["Muscular Atrophy"], ["muscle atroph*"], emtree=["muscle atrophy"]), CS[1]]
    q = {db: S.build_query(cs, db, None, ["review"], 3) for db in S.DBS}
    assert " NOT TS=(" in q["Web of Science"] and "AND NOT" not in q["Web of Science"]
    assert "AND NOT TITLE-ABS-KEY(" in q["Scopus"]
    assert "(muscle AND atroph*)" in q["Europe PMC"] and '(MESH:"Muscular Atrophy")' in q["Europe PMC"]     # 구 안의 *와 맨몸 MESH:는 0건·감소
    assert "(muscle NEXT atroph*):ti,ab,kw" in q["Cochrane Library"] and '[mh "Muscular Atrophy"]' in q["Cochrane Library"]
    assert "'muscle atrophy'/exp" in q["Embase"] and "'muscular atrophy'/exp" not in q["Embase"]
    only = [S.Concept("A", "P", ["Muscular Atrophy"], []), CS[1]]
    assert "Muscular Atrophy" in S.build_query(only, "Scopus")                                            # 주제어만 있어도 개념이 안 빠진다


def test_old_projects_keep_their_query():
    old = {"concepts": [{"name": "P", "role": "P", "headings": "", "terms": "mice", "explode": True},
                        {"name": "I", "role": "I", "headings": "", "terms": "tea", "explode": True}],
           "limits": {"year_from": 2000, "year_to": None, "english_only": False, "exclude_human_only": False}, "exclude": []}
    for extra in ([], [{"name": "O", "role": "O", "headings": "", "terms": "mass", "explode": True}]):
        cs, lim, ex, v = S.from_state({**old, "concepts": old["concepts"] + extra})
        assert S.build_query(cs, "PubMed", lim, ex, v) == S.build_query(cs, "PubMed", lim, ex)


def test_links():
    assert S.db_link("PubMed", '"a b"[tiab]') == "https://pubmed.ncbi.nlm.nih.gov/?term=%22a%20b%22%5Btiab%5D"
    assert S.db_link("Embase", "x") == "" and S.db_link("PubMed", "x" * 9000) == "" and S.db_link("PubMed", "") == ""


def _ncbi(url, params):
    """PubMed 흉내: 제목 검색이면 1편, 아니면 기준 논문 2편 중 2편."""
    import json
    t = params.get("term", "")
    if "efetch" in url:
        return (b"<X>" + b"".join(b"<PubmedArticle><DescriptorName>Muscle, Skeletal</DescriptorName><DescriptorName>Mice</DescriptorName>"
                                  b"</PubmedArticle>" for _ in range(2)) + b"</X>")
    if "esummary" in url:
        return json.dumps({"result": {"11111": {"title": "one"}, "22222": {"title": "two"}}}).encode()
    if "europepmc" in url:
        return json.dumps({"hitCount": 9}).encode()
    ids = (["11111"] if "[ti]" in t else ["11111", "22222"]) if "[uid]" in t else ["22222"] if "[aid]" in t else []
    return json.dumps({"esearchresult": {"count": "7", "idlist": ids, "warninglist": {"quotedphrasesnotfound": ['"zzz"[tiab]']}}}).encode()


def test_live_check_and_supplement():
    import io

    from docx import Document

    import search_live as L
    import search_report
    seeds, lost = L.resolve("11111, https://doi.org/10.1/x nonsense", _ncbi)
    assert [s["pmid"] for s in seeds] == ["11111", "22222"] and lost == ["nonsense"]
    r = L.compare(CS, LIM, [], seeds, _ncbi)
    assert [len(r["rows"][str(v)]["found"]) for v in S.VERSIONS] == [2, 2, 2, 1, 1] and r["missing"] == ['"zzz"[tiab]'] and not r["lost"]
    assert L.recommend(r["rows"], 2) == 2 and L.recommend(r["rows"], 12) == 3
    assert L.seed_headings(["11111", "22222"], [], _ncbi) == [("Muscle, Skeletal", 2)]
    state = {"concepts": [{"name": c.name, "role": c.role, "headings": "\n".join(c.headings), "terms": "\n".join(c.terms)} for c in CS],
             "version": 2, "dbs": ["PubMed", "Embase"]}
    sig = L.signature(state)
    hist = L.history(CS, S.Limits(), [], 2, _ncbi)
    assert hist[-1]["query"] == "#5 AND #10" and all(h["hits"] == 7 for h in hist)
    full = {**state, "live": {**r, "sig": sig, "date": "2027-01-02"}, "history": {"rows": hist, "sig": sig, "version": 2, "date": "2027-01-02"}}

    def text(s):
        d = Document(io.BytesIO(search_report.to_docx(s)))
        return "\n".join([p.text for p in d.paragraphs] + [c.text for t in d.tables for row in t.rows for c in row.cells])
    t = text(full)
    assert "2/2 (100%)" in t and "PRISMA-S checklist" in t and "'hindlimb suspension'/exp" in t and "Scopus" not in t
    changed = {**full, "concepts": full["concepts"][:1]}                       # 검색어를 바꾸면 옛 건수·재현율을 쓰지 않는다
    assert "100%" not in text(changed) and "2027-01-02" not in text(changed)


def test_page_remembers_version(tmp_path, monkeypatch):
    monkeypatch.setattr(projects, "PROJECTS_DIR", tmp_path / "projects")
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=120)
    slug = projects.create_project("s")["slug"]
    at.session_state["active_project"], at.session_state["nav"] = slug, "search"
    at.run()
    at.text_area(key="sb_t0").set_value("mice").run()
    at.radio(key="sb_ver").set_value(1).run()
    at.button(key="nav_pico").click().run()
    at.button(key="nav_search").click().run()
    assert not at.exception and at.radio(key="sb_ver").value == 1
    assert projects.load_project_state(slug, "search_builder")["version"] == 1
    at.button(key="nav_dashboard").click().run()
    assert not at.exception
