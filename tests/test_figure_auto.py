"""그래프 읽기: 값을 아는 그림을 되읽는다. '확실'이라고 한 값은 틀리면 안 된다."""
import io

import numpy as np
import pytest

import figure_auto as FA
import figure_pdf as FP
from tools.bench_figure_auto import plt, score

ocr = pytest.mark.skipif(not FA.HAS_OCR, reason="tesseract 없음")


def bars(means=(12, 7.5, 18.2), errs=(1.1, .8, 2.4), top=25, labels=("CON", "HU", "HU+AX"), dpi=150, box=False, w=.6, face="white"):
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    k = len(means)
    ax.bar(range(k), means, w, color=face, edgecolor="black", yerr=[np.zeros(k), errs], capsize=4)
    ax.set_ylim(0, top)
    ax.set_xticks(range(k), labels)
    if not box:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    b = io.BytesIO()
    fig.savefig(b, dpi=dpi)
    plt.close(fig)
    return b.getvalue()


@ocr
def test_error_bar_lengths_differ_between_bars():
    """V37 버그: 오차가 실제 길이와 상관없이 모든 막대에서 같은 값(윗변 두께)으로 나왔다."""
    r = FA.analyze(bars())
    assert [i.error for i in r.items] == pytest.approx([1.1, .8, 2.4], abs=.15) and all(i.sure for i in r.items)


@ocr
@pytest.mark.parametrize("kw", [{"box": True}, {"w": 1.0}, {"w": 1.0, "box": True, "face": "#dddddd"}, {"face": "black", "box": True}])
def test_frame_and_touching_bars(kw):
    r = FA.analyze(bars(**kw))
    assert [i.mean for i in r.items] == pytest.approx([12, 7.5, 18.2], abs=.25)


@ocr
def test_known_charts_benchmark():
    r = score(30, 11)
    assert r["mean_bad"] == 0 and r["sure_bad"] == 0 and r["count_ok"] >= 27, {k: v for k, v in r.items() if k != "why"}


def test_uneven_bars_are_not_sure():
    r = FA.analyze(bars(means=(12, 12, 5), w=1.0, face="black"), (0.0, 25.0, False))        # 같은 높이로 붙은 검은 막대는 나눌 수 없다
    assert len(r.items) == 2 and not any(i.sure for i in r.items) and any("폭" in m for m in r.messages)


def test_axis_at_the_bottom_edge_does_not_crash():
    from PIL import Image
    im = Image.open(io.BytesIO(bars()))
    cut = FA.analyze(bars()).axis.bottom + 4
    b = io.BytesIO()
    up = FA._load(bars())[4]
    im.crop((0, 0, im.width, cut // up)).save(b, "PNG")
    FA.analyze(b.getvalue(), (0.0, 25.0, False))


def chart_pdf(png: bytes, caption: str) -> bytes:
    pytest.importorskip("reportlab")
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas
    b = io.BytesIO()
    c = canvas.Canvas(b, pagesize=(595, 842))
    c.setFont("Helvetica", 10)
    c.drawString(60, 790, "Soleus weight decreased (Fig. 1). Body text goes on here.")
    c.drawImage(ImageReader(io.BytesIO(png)), 80, 520, 240, 198)
    c.drawString(60, 500, caption)
    c.drawString(60, 440, "Rats were fed for 4 weeks and more body text follows in this paragraph.")
    c.showPage()
    c.save()
    return b.getvalue()


def test_finds_figure_with_caption_in_pdf():
    figs = FP.find_figures(chart_pdf(bars(), "Fig. 1. Soleus weight. Values are mean ± SEM (n = 8)."))
    assert [(f.name, f.page) for f in figs] == [("1", 1)] and "n = 8" in figs[0].caption and "Rats were" not in figs[0].caption
    x0, t, x1, b = figs[0].bbox
    assert x0 < 80 and x1 > 320 and t < 124 and 322 <= b < 345
