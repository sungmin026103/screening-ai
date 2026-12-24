"""PDF 지표 추출 화면: 올리기 → 군 고르기 → 확인 → 메타분석. 확인하지 않은 값은 나가지 않는다."""
import time
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import data_extract_page as P
import data_extraction as D
import projects

pytest.importorskip("reportlab")
from tests.test_pdf_tables import ROWS, X, make  # noqa: E402

APP = str(Path(__file__).resolve().parents[2] / "app.py")


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(projects, "PROJECTS_DIR", tmp_path / "projects")
    slug = projects.create_project("A")["slug"]
    projects.save_pico(slug, {"population": "rats", "intervention": "AX"})
    data = make([(ROWS[0][0], ROWS[0][1][:2]), ("Body weight", ["200 ± 10", "210 ± 11"])], xs=X[:2], heads=("HU", "HU+AX"), spans=())
    p = P.read_paper(data, "kim.pdf")
    f = P._pdf_file(slug, p["sha"])
    f.parent.mkdir()
    f.write_bytes(data)
    projects.save_project_state(slug, P.STATE, {"papers": {p["sha"]: p}, "outcomes": "Soleus: soleus weight"})
    at = AppTest.from_file(APP, default_timeout=120)
    at.query_params["p"], at.query_params["v"] = slug, "data_extract"
    at.run()
    assert not at.exception, at.exception
    return at, slug


def _by(at, kind, prefix):
    return [w for w in getattr(at, kind) if (w.key or "").startswith(prefix)]


def _send(at):
    return [b for b in at.button if b.key == "dx_send"]


def test_only_confirmed_rows_reach_meta_analysis(app):
    at, slug = app
    vals = {w.key.rsplit("_", 2)[-2] + "_" + w.key.rsplit("_", 1)[-1]: w.value for w in _by(at, "text_input", "dx_r_")}
    assert vals["Mean_treat"] == "53.6" and vals["Mean_control"] == "45" and vals["N_treat"] == "6"      # 군 짝은 PICO 중재로 제안
    assert float(vals["SD_treat"]) == pytest.approx(6.71 * 6 ** .5, rel=1e-4)                            # SEM → SD
    assert not _send(at)
    _by(at, "checkbox", "dx_ok_")[0].check().run()
    assert not at.exception and not _send(at) and any("연구 정보를 확인하지 않은" in w.value for w in at.warning)
    [w for w in _by(at, "text_input", "dx_s_") if w.key.endswith("_study")][0].set_value("Kim (2020)").run()
    _by(at, "checkbox", "dx_sok_")[0].check().run()
    assert _send(at)
    # 확인한 뒤 숫자를 고치면 확인이 풀린다
    [w for w in _by(at, "text_input", "dx_r_") if w.key.endswith("Mean_treat")][0].set_value("99").run()
    recs, _ = P.confirmed(projects.load_project_state(slug, P.STATE))
    assert recs == []


def test_missing_n_blocks_confirmation(app):
    at, slug = app
    [w for w in _by(at, "text_input", "dx_r_") if w.key.endswith("N_treat")][0].set_value("").run()
    assert not at.exception and _by(at, "checkbox", "dx_ok_")[0].disabled


def test_send_opens_meta_page(app):
    at, slug = app
    [w for w in _by(at, "text_input", "dx_s_") if w.key.endswith("_study")][0].set_value("Kim (2020)").run()
    _by(at, "checkbox", "dx_sok_")[0].check().run()
    _by(at, "checkbox", "dx_ok_")[0].check().run()
    _send(at)[0].click().run()
    assert not at.exception and at.session_state["nav"] == "meta" and projects.load_project_state(slug, "meta_files")


def test_deselected_group_is_not_exported(app):
    at, slug = app
    _by(at, "checkbox", "dx_ok_")[0].check().run()
    _by(at, "multiselect", "dx_t_")[0].set_value([]).run()
    assert not at.exception
    assert not next(iter(projects.load_project_state(slug, P.STATE)["papers"].values()))["rows"]


@pytest.mark.skipif(not __import__("figure_auto").HAS_OCR, reason="tesseract 없음")
def test_graph_only_outcome(tmp_path, monkeypatch):
    """표에 없는 지표: 그래프에서 읽고, 확인해야 나가고, 막대를 바꾸면 확인이 풀린다."""
    from tests.test_figure_auto import bars, chart_pdf
    monkeypatch.setattr(projects, "PROJECTS_DIR", tmp_path / "projects")
    slug = projects.create_project("A")["slug"]
    data = chart_pdf(bars(), "Fig. 1. Soleus weight. Values are mean ± SEM (n = 8).")
    p = P.read_paper(data, "lee.pdf")
    p["study"]["study"], p["study_ok"] = "Lee (2021)", True
    f = P._pdf_file(slug, p["sha"])
    f.parent.mkdir()
    f.write_bytes(data)
    projects.save_project_state(slug, P.STATE, {"papers": {p["sha"]: p}, "outcomes": "Soleus: soleus weight"})
    at = AppTest.from_file(APP, default_timeout=120)
    at.query_params["p"], at.query_params["v"] = slug, "data_extract"
    at.run()
    _by(at, "button", "dx_ga_")[0].click().run()
    assert not at.exception, at.exception
    _by(at, "selectbox", "dx_g1_")[0].set_value(2).run()
    _by(at, "selectbox", "dx_g2_")[0].set_value(1).run()
    assert not at.exception, at.exception
    vals = {"_".join(w.key.rsplit("_", 2)[-2:]): w.value for w in _by(at, "text_input", "dx_r_")}
    assert float(vals["Mean_treat"]) == pytest.approx(18.2, abs=.2) and float(vals["Mean_control"]) == pytest.approx(7.5, abs=.2)
    assert float(vals["SD_treat"]) == pytest.approx(2.4 * 8 ** .5, rel=.06) and vals["N_treat"] == "8"
    assert not _send(at)
    _by(at, "checkbox", "dx_ok_")[0].check().run()
    recs, _ = P.confirmed(projects.load_project_state(slug, P.STATE))
    assert len(recs) == 1 and "그래프에서 읽은 근삿값" in recs[0]["Note_source"] and _send(at)
    _by(at, "selectbox", "dx_g2_")[0].set_value(0).run()
    assert P.confirmed(projects.load_project_state(slug, P.STATE))[0] == []
