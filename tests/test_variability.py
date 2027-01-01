"""lnRR · lnVR · lnCVR: R(metafor·clubSandwich) 기준값, 그림, 화면."""
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import variability as V

FIX = Path(__file__).parent / "app" / "fixtures"
DATA = pd.read_csv(FIX / "variability.csv")
REF = pd.read_csv(FIX / "ref_variability.csv").set_index("measure")          # ref_variability.R


@pytest.mark.parametrize("m", list(V.MEASURES))
def test_matches_r(m):
    f = V.result(DATA, "x", m)["fit"]
    got = [f.mu, f.ci_lb, f.ci_ub, f.pval, f.pi_lb, f.pi_ub, f.tau2_L3, f.tau2_L2, f.cr2_p]
    assert got == pytest.approx(REF.loc[m, ["est", "lb", "ub", "p", "pi_lb", "pi_ub", "s3", "s2", "cr2_p"]].tolist(), abs=1e-5)


def test_shared_control_uses_the_control_variance():
    d, _ = V.effects(DATA)
    W = V.che_v(d, "lnVR")
    i = np.where(d["Study"] == "S02 (2012)")[0]
    assert W[i[0], i[1]] == pytest.approx(1 / (2 * (d["N_control"].iloc[i[0]] - 1)))      # 같은 대조군
    j = np.where(d["Study"] == "S01 (2011)")[0]
    assert W[j[0], j[1]] == pytest.approx(.5 * np.sqrt(W[j[0], j[0]] * W[j[1], j[1]]))      # 다른 대조군: ρ = 0.5
    assert W[i[0], j[0]] == 0


def test_skips_what_cannot_be_computed():
    bad = DATA.copy()
    bad.loc[0, "Mean_control"] = -1
    res, notes = V.analyze([("A", bad), ("few", DATA.head(3)), ("yi only", pd.DataFrame({"Study": ["a"], "yi": [1], "vi": [1]}))])
    assert list(res) == ["A"] and len([n for n in notes if "A:" in n and "1행" in n]) >= 1
    assert any(n.startswith("few") for n in notes) and any(n.startswith("yi only") for n in notes)


def test_zip_has_every_figure():
    res, _ = V.analyze([("Serum TC", DATA)])
    with zipfile.ZipFile(io.BytesIO(V.build_zip(res, formats=("png",), dpi=40))) as z:
        names = z.namelist()
    assert len([n for n in names if n.endswith(".png")]) == 5 and "variability_numbers.xlsx" in names
