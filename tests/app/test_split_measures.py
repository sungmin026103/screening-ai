"""한 시트에 여러 지표·조직이 섞인 추출 엑셀: 서로 다른 지표를 말없이 합치지 않는다."""
import io

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import extraction as E
import projects
from tests.app.test_meta_tabs import APP


def _book(matrix=True) -> bytes:
    rng = np.random.default_rng(1)
    rows = []
    for out, mat, base in (("TC", "serum", 100), ("tc", "plasma", 100), ("Hepatic_TC", "liver", 5), ("TC", "liver", 5), ("ALT", "serum", 40)):
        for i in range(3):
            r = dict(Study=f"{out}{mat}{i} (20{10 + i})", Outcome=out, Matrix=mat, Mean_treat=base * 1.3 + rng.normal(0, base / 20), SD_treat=base / 8,
                     N_treat=8, Mean_control=base, SD_control=base / 8, N_control=8)
            rows.append(r if matrix else {k: v for k, v in r.items() if k != "Matrix"})
    b = io.BytesIO()
    pd.DataFrame(rows).to_excel(b, sheet_name="메타분석용", index=False)
    return b.getvalue()


def test_split_names_and_tissues():
    d = E.read_extraction_workbook(io.BytesIO(_book()))[0]["메타분석용"]
    assert {k: len(g) for k, g in E.split_by_measure(d)} == {"TC [Circulating]": 6, "TC [Liver]": 6, "ALT [Circulating]": 3}


@pytest.mark.parametrize("matrix,first", [(True, 3), (False, 1)])
def test_page_splits_by_default_only_with_a_tissue_column(tmp_path, monkeypatch, matrix, first):
    monkeypatch.setattr(projects, "PROJECTS_DIR", tmp_path / "projects")
    at = AppTest.from_file(APP, default_timeout=180)
    at.session_state["active_project"] = projects.create_project("m")["slug"]
    at.session_state["nav"] = "meta"
    xl = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    at.session_state["_ka_files"] = {"meta_upload_v37": ([("x.xlsx", xl, _book(matrix))], 0, True)}
    at.run()
    assert not at.exception, at.exception
    assert any("서로 다른 지표" in i.value for i in at.info)
    n = lambda: len(next(d.value for d in at.dataframe if "추천" in d.value))  # noqa: E731
    assert n() == first
    at.toggle(key="meta_split").set_value(not matrix).run()
    assert not at.exception and n() == (1 if matrix else 3)
