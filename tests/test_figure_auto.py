"""그래프 읽기: 값을 아는 그림을 되읽는다. '확실'이라고 한 값은 거의 틀리지 않아야 한다."""
import io

import numpy as np
import pytest

import figure_auto as FA
import figure_pdf as FP
from tools.bench_figure_auto import plt, score

ocr = pytest.mark.skipif(not FA.HAS_OCR, reason="tesseract 없음")


def bars(means=(12, 7.5, 18.2), errs=(1.1, .8, 2.4), top=25, labels=("CON", "HU", "HU+AX"), dpi=150, box=False, w=.6, face="white", hatch=None, font="DejaVu Sans", axis="black", offset=0):
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    k = len(means)
    ax.bar(range(k), means, w, color=face, edgecolor="black", yerr=[np.zeros(k), errs], capsize=4, hatch=hatch)
    ax.set_ylim(0, top)
    ax.set_xticks(range(k), labels)
    if not box:
        ax.spines[["top", "right"]].set_visible(False)
    for sp in ax.spines.values():
        sp.set_color(axis)
    ax.tick_params(color=axis)
    if offset:
        ax.spines["left"].set_position(("outward", offset))
    for t in ax.get_yticklabels():
        t.set(fontfamily=font, fontweight="bold")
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
    # 새 그림 300장에서 '확실' 822개 중 3개(0.4%)가 틀렸다. 글꼴·tesseract가 OS마다 달라 30장에서 1개까지는 받아들인다.
    assert r["sure_bad"] <= 1 and r["mean_bad"] <= 10 and r["sure"] >= 60 and r["count_ok"] >= 27, {k: v for k, v in r.items() if k != "why"}


@ocr
def test_decimal_axis_is_not_read_ten_times_too_big():
    """실제 논문 그림에서 '1.5'를 '15'로 읽어 값이 10배가 되던 문제."""
    r = FA.analyze(bars(means=(.8, 1.1, .4), errs=(.1, .1, .05), top=1.5, font="Liberation Sans", dpi=200))
    assert [i.mean for i in r.items] == pytest.approx([.8, 1.1, .4], abs=.02) and all(i.sure for i in r.items)


def test_cropped_graph_is_not_sure():
    from PIL import Image
    im = Image.open(io.BytesIO(bars(top=20)))
    b = io.BytesIO()
    im.crop((0, 45, im.width, im.height)).save(b, "PNG")         # 가장 높은 막대의 cap이 잘린다
    r = FA.analyze(b.getvalue(), (0.0, 15.0, False))
    assert r.items and not any(i.sure for i in r.items) and any("잘렸을" in m for m in r.messages)


def test_no_room_for_numbers_left_of_the_axis():
    assert FA._tick_label(np.full((60, 90), 255.), 30, 0, 25) is None


def test_two_labels_are_not_enough_to_be_sure():
    ax = FA.Axis(x0=10, x1=12, top=0, bottom=100, base=100, base_bottom=101, right=200)
    ax.ticks, ax.own, msgs = [0., 50., 100.], [0., 50.], []
    assert FA.calibrate(ax, [{"y": 0., "v": 15., "t": "15", "h": 8}, {"y": 50., "v": 10., "t": "10", "h": 8}], msgs) and ax.doubt


@ocr
def test_striped_bars_are_not_split():
    assert len(FA.analyze(bars(hatch="||", w=.7)).items) == 3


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


@ocr
@pytest.mark.parametrize("kw", [{"axis": "#bfbfbf"}, {"axis": "#868686", "face": "black"}, {"offset": 5, "face": "black"}])
def test_pale_or_detached_axis_is_not_replaced_by_a_bar_side(kw):
    """실제 논문: 축이 옅은 회색이거나 x축과 떨어져 있으면 막대 옆면을 y축으로 잡아 그래프 위쪽이 잘렸다."""
    png = bars(dpi=300, **kw)
    boxes = FA.find_panels(png)
    assert len(boxes) == 1 and boxes[0][1] < 60                     # 그래프 하나, 맨 위 눈금까지
    r = FA.analyze(FA.crop_bytes(png, boxes[0]))
    assert [i.mean for i in r.items] == pytest.approx([12, 7.5, 18.2], abs=.25)


def test_broken_edge_column_of_the_axis_does_not_shorten_the_graph():
    """축선 왼쪽의 번진 열이 중간에서 끊겨도 그래프 위쪽을 자르지 않는다."""
    from PIL import Image
    png = bars(dpi=300)
    a = np.asarray(Image.open(io.BytesIO(png)).convert("L")).copy()
    x0, _, _, _ = FA.find_panels(png)[0]
    ax = FA._find_axis(a < 170, [])
    a[(ax.top + ax.bottom) // 2:ax.bottom + 1, ax.x0 - 5:ax.x0] = 90
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG")
    assert FA.find_panels(b.getvalue())[0][1] == FA.find_panels(png)[0][1]


def test_photo_is_not_a_graph():
    from PIL import Image
    rng = np.random.default_rng(0)
    a = np.clip(rng.normal(190, 25, (600, 800)), 0, 255).astype(np.uint8)
    a[100:500, 200:203], a[497:500, 200:700] = 60 + 130, 190
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG")
    assert FA.find_panels(b.getvalue()) == []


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


def test_region_grows_up_when_the_figure_is_cut():
    data = chart_pdf(bars(), "Fig. 1. Soleus weight.")
    f = FP.find_figures(data)[0]
    half = FP.Fig(f.name, f.page, (f.bbox[0], 250, *f.bbox[2:]), f.caption)        # 영역이 그래프 중간부터 잡힌 경우
    assert FP._grow(data, half)[1] < 150 and FP._grow(data, f)[1] == pytest.approx(f.bbox[1], abs=1)
