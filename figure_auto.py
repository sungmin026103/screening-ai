"""SR Studio — 그래프 이미지 자동 값 추출(막대·점 그래프).

이미지 한 장을 받아
  1) y축 선·눈금을 찾고, 눈금 숫자를 OCR로 읽어 축을 자동 보정(선형/로그),
  2) 막대(채움·빈 막대·색 막대·묶음 막대) 또는 점(mean marker)을 찾고,
  3) 위쪽 오차 막대 끝(cap)을 찾아
Mean과 오차(그림에 그려진 값: SEM 또는 SD)를 돌려준다. SD 변환(SEM × √n)은 화면에서 한다.

좌표 약속: 픽셀 행 r의 중심 = r. 선 두께가 있는 요소(눈금·막대 윗변·cap)는 두께의 중심을 쓴다.
OCR: pytesseract(+ tesseract 실행 파일). 없으면 눈금 숫자를 읽지 못했다고 알리고, 화면에서
가장 아래·위 눈금 값 두 개만 입력받아 같은 방식으로 보정한다.
"""
from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:  # OCR은 선택 사항 — 없으면 눈금 값 2개 입력으로 대체
    import pytesseract
    pytesseract.get_tesseract_version()
    HAS_OCR = True
except Exception:  # pragma: no cover - 환경에 따라
    pytesseract = None
    HAS_OCR = False


# ---------------------------------------------------------------------------
# 결과 구조
# ---------------------------------------------------------------------------
@dataclass
class Axis:
    x0: int                     # y축 선 왼쪽 열
    x1: int                     # y축 선 오른쪽 열
    top: int                    # y축 선 위 끝 행
    bottom: int                 # y축 선 아래 끝 행
    base: int                   # x축 선 윗면 행(막대가 서는 기준). x축이 없으면 y축 아래 끝
    base_bottom: int
    right: int                  # 그림 영역 오른쪽 끝 열
    ticks: list = field(default_factory=list)          # 눈금 중심 행
    labels: list = field(default_factory=list)         # (행, 값, 글자)
    a: float | None = None      # value = a + b * row (로그면 log10(value))
    b: float | None = None
    log: bool = False
    ocr_ok: bool = False

    def value(self, row: float) -> float:
        v = self.a + self.b * row
        return float(10 ** v) if self.log else float(v)


@dataclass
class Item:
    x0: int
    x1: int
    xc: float
    top: float                  # Mean 위치(행)
    err: float | None           # 위쪽 오차 끝(행)
    kind: str                   # bar | point
    label: str = ""
    sure: bool = True               # 오차 끝(cap)을 대칭 cap으로 확인했는지
    mean: float | None = None
    error: float | None = None


@dataclass
class Result:
    ok: bool
    axis: Axis | None
    items: list
    messages: list
    overlay: bytes | None = None
    size: tuple = (0, 0)


# ---------------------------------------------------------------------------
# 기본 처리
# ---------------------------------------------------------------------------
def _load(data: bytes):
    im = Image.open(io.BytesIO(data))
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        bg.alpha_composite(im)
        im = bg
    im = im.convert("RGB")
    up = 1
    if max(im.size) < 700:                      # 작은 그림은 키워 처리(선이 1 px 미만으로 뭉개지는 것 방지)
        up = int(min(4, math.ceil(1000 / max(im.size))))
        im = im.resize((im.width * up, im.height * up), Image.BICUBIC)
    rgb = np.asarray(im).astype(np.int16)
    gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2])
    sat = rgb.max(2) - rgb.min(2)
    return im, rgb, gray, sat, up


def _runs(mask_1d: np.ndarray):
    """True 연속 구간 (start, end) 목록(end 포함)."""
    m = np.concatenate([[False], mask_1d.astype(bool), [False]])
    d = np.diff(m.astype(np.int8))
    s = np.where(d == 1)[0]
    e = np.where(d == -1)[0] - 1
    return list(zip(s.tolist(), e.tolist()))


def _longest_run(mask_1d):
    best = (0, -1, -1)
    for s, e in _runs(mask_1d):
        if e - s + 1 > best[0]:
            best = (e - s + 1, s, e)
    return best


def _group(idx, gap=1):
    out = []
    for i in sorted(idx):
        if out and i - out[-1][-1] <= gap:
            out[-1].append(i)
        else:
            out.append([i])
    return out


# ---------------------------------------------------------------------------
# 1. 축
# ---------------------------------------------------------------------------
def _xline(row: np.ndarray, aw: int, slack: float) -> int:
    """y축 왼쪽 끝에서 시작하는 행에서 x축 선이 끝나는 곳(없으면 0). x축이 y축과 조금 떨어져 시작하는 그림도 받는다."""
    rr = _runs(row)
    if not rr or rr[0][0] > aw + 4:
        return 0
    if rr[0][1] > aw + 4 or len(rr) == 1:
        return rr[0][1]
    nxt = next((r for r in rr[1:] if r[1] - r[0] > 2 * slack), None)
    return nxt[1] if nxt and nxt[0] - aw <= slack else rr[0][1]


def _runs_left(dark: np.ndarray, x0: int, y0: int, y1: int) -> int:
    """y0~y1행의 가로선이 x0에서 왼쪽으로 얼마나 더 이어지는가. 길면 x0은 y축이 아니라 막대 옆면이다."""
    best = 0
    for y in range(max(0, y0), min(dark.shape[0], y1 + 1)):
        seg = dark[y, :x0][::-1]
        best = max(best, int(np.argmin(seg)) if len(seg) and not seg.all() else len(seg))
    return best


def _axis_of(gray: np.ndarray, msgs: list) -> Axis | None:
    """진한 선에서 먼저 찾고, 그것이 막대 옆면이거나 눈금이 없으면 옅은 회색 축까지 찾는다."""
    first = None
    for thr in (170, 215):
        m: list = []
        ax = _find_axis(gray < thr, m)
        if ax is not None and len(ax.ticks) >= 2 and _runs_left(gray < 215, ax.x0, ax.base, ax.base_bottom) <= max(26, 0.05 * gray.shape[1]):
            msgs += m
            return ax
        first = first or (ax, m)
    msgs += first[1]
    return first[0]


def _find_axis(dark: np.ndarray, msgs: list) -> Axis | None:
    H, W = dark.shape
    col_best = [_longest_run(dark[:, x]) for x in range(W)]
    lens = np.array([c[0] for c in col_best])
    cand = np.where(lens >= max(0.30 * H, 20))[0]
    cand = cand[cand < 0.6 * W]
    if len(cand) == 0:
        msgs.append("y축 선을 찾지 못했습니다(세로 축선이 없는 그림).")
        return None
    groups = _group(cand.tolist())
    thin = [g_ for g_ in groups if len(g_) <= max(12, 0.03 * W)]   # 축은 가는 선(진한 막대 제외)
    if not thin:
        msgs.append("y축 선을 찾지 못했습니다.")
        return None
    g = thin[0]
    x0, x1 = g[0], g[-1]
    xm = max(g, key=lambda x: lens[x])
    _, top, bottom = col_best[xm]
    # x축: y축 아래 끝 근처에서 오른쪽으로 길게 이어지는 가로선
    rows = []
    for y in range(max(0, bottom - 25), min(H, bottom + 6)):
        end = _xline(dark[y, x0:], x1 - x0, 0.03 * W)
        if end >= 0.25 * (W - x1):
            rows.append((y, x0 + end))
    if rows:
        gy = _group([r[0] for r in rows])[-1]
        base, base_bottom = gy[0], gy[-1]
        right = max(r[1] for r in rows if r[0] in gy)
    else:
        base = base_bottom = bottom
        right = W - 1
        msgs.append("x축 선이 없어 y축 아래 끝을 기준선으로 씁니다.")
    ax = Axis(x0=x0, x1=x1, top=top, bottom=bottom, base=base, base_bottom=base_bottom, right=right)
    # 눈금: 축 바깥(왼쪽)으로 짧게 나온 가로선. 없으면 안쪽.
    ticks = []
    for side in ("out", "in"):
        rows_ = []
        for y in range(max(0, top - 2), min(H, bottom + 3)):
            if side == "out":
                seg = dark[y, max(0, x0 - 25):x0][::-1]
            else:
                seg = dark[y, x1 + 1:min(W, x1 + 26)]
            n = 0
            for v in seg:
                if not v:
                    break
                n += 1
            if 3 <= n <= 24:
                rows_.append(y)
        groups = [g_ for g_ in _group(rows_) if len(g_) <= max(10, 0.03 * (bottom - top))]
        ticks = [float(np.mean(g_)) for g_ in groups]
        # x축 선 자체(바닥)는 눈금으로 치지 않되, 바닥 눈금은 남긴다
        if len(ticks) >= 2:
            ax.tick_side = side
            break
    ax.ticks = ticks
    return ax


_NUM = re.compile(r"^[-−–]?\d+(?:[.,]\d+)?$")


def _parse_num(t: str):
    t = t.strip().replace("−", "-").replace("–", "-").replace("O", "0").replace("o", "0")
    t = t.strip(".,")
    if re.fullmatch(r"-?0\d+", t):          # '008' = 소수점을 놓친 '0.08'(정수는 0으로 시작하지 않는다)
        neg = t.startswith("-")
        d_ = t.lstrip("-")
        t = ("-" if neg else "") + d_[0] + "." + d_[1:]
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+", t):
        t = t.replace(",", "")
    t = t.replace(",", ".")
    if not _NUM.match(t):
        return None
    try:
        return float(t)
    except ValueError:
        return None


def _ocr_labels(im: Image.Image, ax: Axis, msgs: list) -> list:
    """y축 왼쪽 글자 중 숫자만 (행 중심, 값, 원문). 오른쪽 정렬된 묶음만 남긴다(축 제목 제외)."""
    if not HAS_OCR:
        msgs.append("OCR(tesseract)이 없어 눈금 숫자를 읽지 못했습니다.")
        return []
    W, H = im.size
    spacing = np.median(np.diff(ax.ticks)) if len(ax.ticks) >= 2 else 40
    pad = int(max(8, spacing * 0.6))
    right_edge = ax.x0 - (3 if getattr(ax, "tick_side", "out") == "in" else 2)
    if getattr(ax, "tick_side", "out") == "out":
        # 바깥 눈금 길이만큼 띄운다
        y_mid = int(ax.ticks[len(ax.ticks) // 2]) if ax.ticks else (ax.top + ax.bottom) // 2
        row = np.asarray(im.convert("L"))[y_mid, :ax.x0][::-1] < 170
        n = 0
        for v in row:
            if not v:
                break
            n += 1
        right_edge = ax.x0 - n - 1
    box = (0, max(0, ax.top - pad), max(1, right_edge), min(H, ax.bottom + pad))
    crop = im.convert("L").crop(box)
    txt_h = max(8.0, min(spacing * 0.45, 40.0))
    f = float(np.clip(36.0 / txt_h, 1.0, 6.0))
    big = crop.resize((max(1, int(crop.width * f)), max(1, int(crop.height * f))), Image.LANCZOS)
    big = Image.eval(big, lambda v: 255 if v > 170 else (0 if v < 90 else v))
    found = []
    for psm in (11, 6):
        try:
            d = pytesseract.image_to_data(big, config=f"--psm {psm} -c tessedit_char_whitelist=0123456789.,-−",
                                          output_type=pytesseract.Output.DICT)
        except Exception as exc:  # pragma: no cover
            msgs.append(f"OCR 오류: {exc}")
            return []
        cur = []
        for i, t in enumerate(d["text"]):
            v = _parse_num(t or "")
            if v is None:
                continue
            l, tp, w, h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
            cur.append({"y": box[1] + (tp + h / 2) / f, "v": v, "t": t, "r": (l + w) / f, "w": w / f,
                        "h": h / f, "conf": float(d["conf"][i])})
        if len(cur) > len(found):
            found = cur
        if len(found) >= 3:
            break
    try:   # 지수 표기(4×10⁻¹ 등)는 숫자만 읽으면 엉뚱한 값이 되므로 자동 보정하지 않는다
        free = pytesseract.image_to_string(big, config="--psm 6")
        if re.search(r"[x×X]\s*1\s*0", free):
            msgs.append("눈금이 지수 표기(×10ⁿ)라 자동으로 읽지 않았습니다. 가장 아래·위 눈금 값을 입력하세요.")
            return []
    except Exception:  # pragma: no cover
        pass
    if not found:
        return []
    rmax = max(c["r"] for c in found)
    wmed = float(np.median([c["w"] for c in found]))
    keep = [c for c in found if rmax - c["r"] <= max(0.8 * wmed, 6)]
    keep.sort(key=lambda c: c["y"])
    out = []
    for c in keep:                      # 같은 줄 중복 제거
        if out and abs(out[-1]["y"] - c["y"]) < 0.4 * c["h"]:
            if c["conf"] > out[-1]["conf"]:
                out[-1] = c
            continue
        out.append(c)
    return out


def _tick_label(gray, y: float, right: int, half: float):
    """눈금 하나의 숫자 → (값, 원문) 또는 None. 소수점은 OCR이 자주 빠뜨려 1.5가 15가 되므로 점 모양으로 직접 찾는다."""
    from scipy import ndimage
    if right < 4:                                                     # 축 왼쪽이 잘려 숫자가 없는 그림
        return None
    y0, y1 = max(0, int(y - half)), min(gray.shape[0], int(y + half) + 1)
    ink = gray[y0:y1, :right] < 150
    lab, n = ndimage.label(ink, structure=np.ones((3, 3), bool))
    comps = [(sl[1].start, sl[1].stop, sl[0].start, sl[0].stop) for sl in ndimage.find_objects(lab)
             if sl[0].start > 0 and sl[0].stop < y1 - y0]              # 위아래로 잘린 것은 이웃 글자
    mid = y - y0
    tall = [c for c in comps if c[2] <= mid <= c[3] and c[3] - c[2] >= 6]
    if not tall:
        return None
    last = max(tall, key=lambda c: c[1])
    H = last[3] - last[2]
    group, left = [], last[1] + 1
    for c in sorted(comps, key=lambda c: -c[1]):                      # 오른쪽 끝에서 왼쪽으로 붙어 있는 글자만
        if c[1] > last[1] + 1:
            continue
        if left - c[1] > 0.7 * H:
            break
        group.append(c)
        left = min(left, c[0])
    base = last[3]
    digits = [c for c in group if c[3] - c[2] >= 0.75 * H]
    small = [c for c in group if c not in digits]
    dots = [c for c in small if c[3] - c[2] <= 0.45 * H and c[1] - c[0] <= 0.4 * H and c[3] >= base - 0.2 * H and c[2] >= base - 0.4 * H]
    minus = [c for c in small if c not in dots and c[1] - c[0] >= 1.5 * (c[3] - c[2]) and c[1] <= min(d[0] for d in digits) + 1]
    if len(small) != len(dots) + len(minus) or len(dots) > 1 or len(minus) > 1 or max(c[3] - c[2] for c in digits) > 1.3 * H:
        return None                                                   # 지수·%·잡음
    digits.sort()
    wide = [b_[0] - a_[1] for a_, b_ in zip(digits, digits[1:]) if not any(a_[1] - 1 <= d[0] <= b_[0] for d in dots)]
    if wide and max(wide) > 0.32 * H:                                 # 넓은 틈: 흐려서 안 보이는 소수점일 수 있다
        return None
    x0, x1 = min(c[0] for c in group), last[1]
    t, b = min(c[2] for c in digits), max(c[3] for c in group)
    crop = Image.fromarray(np.clip(gray[y0 + t:y0 + b, x0:x1], 0, 255).astype(np.uint8))
    f = 44.0 / H
    crop = crop.resize((max(1, round(crop.width * f)), max(1, round(crop.height * f))), Image.LANCZOS)
    page = Image.new("L", (crop.width + 60, crop.height + 40), 255)
    page.paste(crop, (30, 20))
    text = pytesseract.image_to_string(page, config="--psm 7 -c tessedit_char_whitelist=0123456789.,-")
    num = re.sub(r"\D", "", text)
    if not num or len(num) != len(digits):
        return None
    if dots:
        k = sum(d[0] < dots[0][0] for d in digits)
        if k == 0 or k == len(num):
            return None
        comma = dots[0][3] > base + 0.12 * H
        num = num if comma and len(num) - k == 3 else num[:k] + "." + num[k:]
    elif len(num) > 1 and num[0] == "0":
        return None
    return float(num) * (-1 if minus else 1), ("-" if minus else "") + num


def _tick_labels(gray, ax: Axis) -> list:
    """눈금마다 따로 읽은 숫자."""
    if not HAS_OCR or len(ax.ticks) < 2:
        return []
    half = 0.5 * float(np.median(np.diff(sorted(ax.ticks))))
    out = []
    for t in ax.ticks:
        right = ax.x0
        if getattr(ax, "tick_side", "out") == "out":
            while right > 1 and gray[int(round(t)), right - 1] < 200:
                right -= 1
        got = _tick_label(gray, t, right - 1, min(half, 0.06 * gray.shape[0] + 20))
        if got:
            out.append({"y": t, "v": got[0], "t": got[1], "h": 2 * half})
    return out


def _snap(labels, ticks):
    out = []
    for c in labels:
        if ticks:
            t = min(ticks, key=lambda t_: abs(t_ - c["y"]))
            if abs(t - c["y"]) <= max(3.0, 0.6 * c["h"]):
                out.append((t, c["v"], c["t"]))
                continue
        out.append((c["y"], c["v"], c["t"]))
    return out


def _ransac(pts, log=False):
    """value(또는 log10 value) = a + b·row. 반환 (a, b, inliers, rmse)."""
    P = [(r, (math.log10(v) if log else v)) for r, v, _ in pts if (v > 0 or not log)]
    if len(P) < 2:
        return None
    vals = np.array([p[1] for p in P])
    rows = np.array([p[0] for p in P])
    gap = np.diff(np.unique(rows))
    if not len(gap):
        return None
    gap = float(gap.min())                                 # 이웃 눈금 사이(px)
    best = None
    for i in range(len(P)):
        for j in range(i + 1, len(P)):
            if abs(rows[j] - rows[i]) < 2:
                continue
            b = (vals[j] - vals[i]) / (rows[j] - rows[i])
            if b >= 0:
                continue
            a = vals[i] - b * rows[i]
            inl = np.abs(a + b * rows - vals) <= 0.15 * abs(b) * gap
            if best is None or inl.sum() > best[2].sum():
                best = (a, b, inl)
    if best is None or best[2].sum() < 2:
        return None
    inl = best[2]
    b, a = np.polyfit(rows[inl], vals[inl], 1)
    rmse = float(np.sqrt(np.mean((a + b * rows[inl] - vals[inl]) ** 2))) / (abs(b) * gap)
    return float(a), float(b), inl, rmse


def _pow10_variant(pts):
    """matplotlib 로그 눈금 '10¹'을 OCR이 '101'로 읽은 경우 → 10^1."""
    out = []
    for r, v, t in pts:
        m = re.fullmatch(r"10(-?\d)", str(t).replace("−", "-").strip())
        if not m:
            return None
        out.append((r, 10.0 ** int(m.group(1)), t))
    return out


def calibrate(ax: Axis, labels: list, msgs: list) -> bool:
    pts = _snap(labels, ax.ticks)
    ax.labels = pts
    cands = []
    for log in (False, True):
        r = _ransac(pts, log)
        if r:
            cands.append((int(r[2].sum()), -r[3], log, r, pts))
    alt = _pow10_variant(pts) if len(pts) >= 2 else None
    if alt:
        r = _ransac(alt, True)
        if r:
            cands.append((int(r[2].sum()) + 1, -r[3], True, r, alt))
    if not cands:
        msgs.append("눈금 숫자로 축을 맞추지 못했습니다.")
        return False
    cands.sort(key=lambda c: (c[0], c[1], not c[2]), reverse=True)
    n, _, log, (a, b, inl, rmse), used = cands[0]
    # 선형·로그가 모두 맞으면 선형(값 간격이 일정)
    lin = [c for c in cands if not c[2]]
    if log and lin and lin[0][0] >= n:
        n, _, log, (a, b, inl, rmse), used = lin[0]
    # 숫자가 없는 눈금도 같은 간격이면 써서 기울기를 더 정확히(라벨이 2~3개뿐인 그림)
    if not log and len(ax.ticks) >= 3:
        sp = float(np.median(np.diff(sorted(ax.ticks))))
        r0 = next(r_ for (r_, _v, _t), k in zip(used, inl) if k)
        on = [t_ for t_ in ax.ticks if abs((t_ - r0) / sp - round((t_ - r0) / sp)) <= 0.1]      # 같은 간격에 있는 눈금(숫자가 없어도)
        if len(on) >= max(3, n):
            # 값은 읽은 숫자에서, 위치는 모든 눈금에서: 칸 번호 → 값(숫자), 칸 번호 → 행(눈금)
            k_of = lambda r_: round((r_ - r0) / sp)  # noqa: E731
            lab_k = [(k_of(r_), v_) for (r_, v_, _t), k in zip(used, inl) if k]
            if len({k for k, _ in lab_k}) >= 2:
                q, p = np.polyfit([k for k, _ in lab_k], [v_ for _, v_ in lab_k], 1)
                b2, a2 = np.polyfit(on, [p + q * k_of(t_) for t_ in on], 1)
                if b2 < 0 and abs(b2 - b) / abs(b) < 0.05:
                    a, b = float(a2), float(b2)
    ax.a, ax.b, ax.log, ax.ocr_ok = a, b, log, True
    ax.labels = [p for p, k in zip(used, inl) if k] if len(inl) == len(used) else used
    own = {round(r_) for r_ in getattr(ax, "own", ())}
    ax.doubt = n < 0.6 * len(pts) or sum(round(r_) in own for r_, _v, _t in ax.labels) < 3      # 모양까지 확인한 숫자 3개 이상
    if ax.doubt:
        msgs.append(f"축을 눈금 {n}개로만 맞췄습니다. 초록 숫자가 그림의 눈금과 같은지 꼭 보고, 다르면 눈금 값을 직접 넣으세요.")
    elif n < len(pts):
        msgs.append(f"눈금 숫자 {len(pts)}개 중 {n}개로 축을 맞췄습니다(나머지는 잘못 읽었거나, 중간이 끊긴 축일 수 있음).")
    return True


def calibrate_manual(ax: Axis, v_low: float, v_high: float, log: bool = False) -> bool:
    """OCR 없이: 가장 아래 눈금 = v_low, 가장 위 눈금 = v_high."""
    if len(ax.ticks) < 2:
        return False
    r_lo, r_hi = max(ax.ticks), min(ax.ticks)
    f = (lambda v: math.log10(v)) if log else (lambda v: v)
    b = (f(v_high) - f(v_low)) / (r_hi - r_lo)
    ax.a, ax.b, ax.log = f(v_low) - b * r_lo, b, log
    ax.labels = [(r_lo, v_low, str(v_low)), (r_hi, v_high, str(v_high))]
    return True


def calibrate_two_points(ax: Axis, y_low: float, v_low: float, y_high: float, v_high: float, log: bool = False) -> bool:
    """WebPlotDigitizer-style two-point Y-axis calibration, in analyzed-image pixels.

    Unlike tick-only manual calibration, this works even when the chart has no
    machine-detectable tick marks. The user supplies the two pixel positions.
    """
    if not all(math.isfinite(float(v)) for v in (y_low, v_low, y_high, v_high)):
        return False
    if abs(y_high - y_low) < 1 or (log and (v_low <= 0 or v_high <= 0)):
        return False
    lo = math.log10(v_low) if log else float(v_low)
    hi = math.log10(v_high) if log else float(v_high)
    b = (hi - lo) / (y_high - y_low)
    if not math.isfinite(b) or abs(b) < 1e-14:
        return False
    ax.a, ax.b, ax.log, ax.ocr_ok = lo - b * y_low, b, bool(log), False
    ax.labels = [(float(y_low), float(v_low), 'manual LOW'), (float(y_high), float(v_high), 'manual HIGH')]
    return True


# ---------------------------------------------------------------------------
# 2. 막대 · 점
# ---------------------------------------------------------------------------
def _medfilt(a, k=5):
    pad = k // 2
    ap = np.pad(a, pad, mode="edge")
    return np.array([np.median(ap[i:i + k]) for i in range(len(a))])


def _find_bars(ink, dark, rgb, ax: Axis):
    """기준선(x축)에 닿아 있는 잉크 덩어리의 열별 맨 위 → 막대 윗변 높이 h(x).
    빈 막대도 테두리로 기준선과 이어져 있으므로 윗변이 잡힌다. 기준선과 떨어진 점·글자·유의성 괄호는 제외."""
    from scipy import ndimage
    H, W = ink.shape
    x_from, x_to = ax.x1 + 2, min(W - 1, ax.right)
    base = ax.base - 1
    plot_h = max(ax.base - ax.top, 10)
    region = ink[:base + 1, x_from:x_to + 1].copy()
    pw = region.shape[1]
    # 연한 회색 격자선: 그 행의 연한 픽셀만 지운다(막대 몸통은 남김)
    sub = rgb[:base + 1, x_from:x_to + 1]
    g_ = 0.299 * sub[..., 0] + 0.587 * sub[..., 1] + 0.114 * sub[..., 2]
    light = (g_ >= 140) & (g_ < 238) & ((sub.max(2) - sub.min(2)) < 30)
    d_ = 3 if getattr(ax, "up", 1) == 1 else 4 * ax.up
    up_ = np.zeros_like(light)
    dn_ = np.zeros_like(light)
    up_[d_:] = light[:-d_]
    dn_[:-d_] = light[d_:]
    thin_light = light & ~up_ & ~dn_                      # 얇은 연한 가로선(막대 몸통 제외)
    for y in np.where(thin_light.sum(1) >= 0.15 * pw)[0]:
        if y >= base - 2 * d_ - 2:                     # 기준선 근처(축선·막대 아랫부분)는 건드리지 않는다
            continue
        for yy in range(max(0, y - d_), min(light.shape[0], y + d_ + 1)):
            region[yy, light[yy] & thin_light[y]] = False
    # 그림 폭 절반 이상 가로지르는 얇은 선(격자선)은 끊는다
    for y in range(region.shape[0] - 3):
        n, s_, e_ = _longest_run(region[y])
        if n >= 0.5 * pw and not region[max(0, y - 3), s_:e_ + 1].mean() > 0.5 and not region[min(region.shape[0] - 1, y + 3), s_:e_ + 1].mean() > 0.5:
            region[y, s_:e_ + 1] = False
    # 그래프 테두리(윗선·오른쪽 선)는 막대가 아니다
    lw = max(2, ax.x1 - ax.x0 + 1)
    for y in range(min(region.shape[0], ax.top + 3 * lw)):
        if region[y].mean() > 0.85:
            region[y] = False
    for x in range(max(0, pw - 4 * lw), pw):
        if region[ax.top + 3 * lw:, x].mean() > 0.95:
            region[:, x] = False
    # 속이 빈 막대는 채우고, 오차선처럼 가는 세로선은 지운다(가로 열기). 끊긴 cap은 기준선과 이어지지 않아 빠진다.
    walls = region.copy()
    clean = ink.copy()                                     # 격자선·테두리를 지운 그림(오차선 찾기용)
    clean[:base + 1, x_from:x_to + 1] = region
    solid = region.copy()
    solid[-1, :] = True                                    # 기준선
    solid = ndimage.binary_fill_holes(solid)
    solid[-1, :] = region[-1, :] | solid[max(0, base - 2), :]
    solid = ndimage.binary_opening(solid, structure=np.ones((1, 3 * lw + 2), bool))
    lab, _n = ndimage.label(solid, structure=np.ones((3, 3), bool))
    touching = np.unique(lab[max(0, base - 3):base + 1, :])
    conn = np.isin(lab, touching[touching > 0])
    h = np.zeros(W, int)
    h[x_from:x_to + 1] = np.where(conn.any(0), base - np.argmax(conn, axis=0) + 1, 0)
    min_h = max(3, int(0.015 * plot_h))
    min_w = max(5, int(0.012 * (x_to - x_from)))
    bars = [(s + x_from, e + x_from) for s, e in _runs(h[x_from:x_to + 1] >= min_h) if e - s + 1 >= min_w]
    # 붙어 있는 막대 나누기: 윗변 높이 변화 또는 색 변화
    out = []
    usual = float(np.median([e - s + 1 for s, e in bars])) if len(bars) >= 3 else 0.0
    for s, e in bars:
        t = base - h[s:e + 1] + 1
        tm = _medfilt(t.astype(float), 7)
        cuts = [s]
        for k in range(1, len(tm)):
            if abs(tm[k] - tm[k - 1]) > 2:
                cuts.append(s + k)
        full = np.array([walls[int(tm[x - s]) + 1:base - 1, x - x_from].mean() if base - 2 > tm[x - s] else 0 for x in range(s, e + 1)])
        inner = full > 0.97
        walls_at = {s + g_[len(g_) // 2] for g_ in _group(np.where(inner)[0].tolist())       # 높이가 같은 빈 막대 사이의 벽
                    if len(g_) <= 3 * lw + 2 and g_[0] > min_w and g_[-1] < e - s - min_w
                    and max(full[g_[0] - 3], full[g_[-1] + 3]) < 0.6}
        if e - s + 1 <= 1.3 * usual:                       # 다른 막대와 폭이 같으면 안쪽 세로줄은 벽이 아니라 무늬
            walls_at = set()
        cuts = sorted(set(cuts) | walls_at)
        cuts.append(e + 1)
        segs = [[a_, b_ - 1, float(np.median(base - h[a_:b_] + 1))] for a_, b_ in zip(cuts[:-1], cuts[1:])]
        # 막대 위에 붙은 오차선·cap·점은 가운데만 솟는다: 양옆 높이가 같고 벽이 없으면 한 막대
        # (솟은 부분의 양 끝이 위아래로 채워져 있으면 옆 막대보다 높은 진짜 막대다)
        def is_bar(a_, b_, t_, low):
            rows_ = walls[int(t_):int(low)]
            k_ = 2 * lw
            ends = [rows_[:, max(0, c - x_from - k_):c - x_from + k_ + 1].any(1).mean() for c in (a_, b_)]
            return min(ends) > 0.8

        i_ = 0
        while i_ < len(segs) - 2:
            for j in range(i_ + 2, len(segs)):
                l_, r_, mid = segs[i_], segs[j], segs[i_ + 1:j]
                if any(m_[2] >= min(l_[2], r_[2]) for m_ in mid) or any(m_[0] in walls_at for m_ in mid + [r_]):
                    continue
                low, peak = min(l_[2], r_[2]), min(m_[2] for m_ in mid)
                bump = low - peak <= 4 * lw or not is_bar(mid[0][0], mid[-1][1], peak, low)      # 앞쪽: 윗변에 걸친 cap
                if abs(l_[2] - r_[2]) <= 2 and bump:
                    segs[i_:j + 1] = [[l_[0], r_[1], max(l_[2], r_[2])]]
                    i_ = -1
                    break
            i_ += 1
        # 좁은 조각(점·글자)은 높이가 가장 가까운 이웃에 합친다. 붙은 막대끼리는 폭이 비슷하다.
        min_seg = max(min_w, int(0.35 * max(g_[1] - g_[0] + 1 for g_ in segs)))
        while len(segs) > 1:
            widths = [g_[1] - g_[0] + 1 for g_ in segs]
            i_ = int(np.argmin(widths))
            if widths[i_] >= min_seg:
                break
            nb = [j for j in (i_ - 1, i_ + 1) if 0 <= j < len(segs)]
            j = min(nb, key=lambda j_: (abs(segs[j_][2] - segs[i_][2]), -widths[j_]))
            lo_, hi_ = min(i_, j), max(i_, j)
            a2, b2 = segs[lo_][0], segs[hi_][1]
            segs[lo_:hi_ + 1] = [[a2, b2, float(np.median(base - h[a2:b2 + 1] + 1))]]
        # 같은 높이로 이어지는 조각은 한 막대
        merged = []
        for a_, b_, tt_ in segs:
            if merged and abs(merged[-1][2] - tt_) <= 2 and a_ not in walls_at:
                merged[-1][1] = b_
                merged[-1][2] = float(np.median(base - h[merged[-1][0]:b_ + 1] + 1))
            else:
                merged.append([a_, b_, tt_])
        segs = [(m[0], m[1]) for m in merged]
        final = []
        for a_, b_ in segs:
            # 색으로 한 번 더 나누기 — 폭이 좁은 색 띠(막대 위 검은 오차선 등)는 무시
            tt = int(np.median(base - h[a_:b_ + 1] + 1))
            y0, y1 = min(base - 2, tt + 4), base - 2
            if y1 - y0 >= 4:
                cols = np.median(rgb[y0:y1, a_:b_ + 1], axis=0)
                runs_c = [[0, 0]]
                for k in range(1, len(cols)):
                    ref = np.median(cols[runs_c[-1][0]:runs_c[-1][1] + 1], axis=0)
                    if np.abs(cols[k] - ref).sum() > 90:
                        runs_c.append([k, k])
                    else:
                        runs_c[-1][1] = k
                wide = [r for r in runs_c if r[1] - r[0] + 1 >= max(min_w, 0.2 * (b_ - a_ + 1))]
                if len(wide) >= 2:
                    # 같은 색이 이어지면 한 막대, 다른 색 넓은 띠끼리 경계에서 자른다
                    pieces = []
                    for r in wide:
                        col_r = np.median(cols[r[0]:r[1] + 1], axis=0)
                        if pieces and np.abs(pieces[-1][2] - col_r).sum() <= 90:
                            pieces[-1][1] = r[1]
                        else:
                            pieces.append([r[0], r[1], col_r])
                    if len(pieces) >= 2:
                        bounds = [a_]
                        for p1, p2 in zip(pieces[:-1], pieces[1:]):
                            bounds.append(a_ + (p1[1] + p2[0]) // 2 + 1)
                        bounds.append(b_ + 1)
                        final += [(x_, y_ - 1) for x_, y_ in zip(bounds[:-1], bounds[1:])]
                        continue
            final.append((a_, b_))
        for a_, b_ in final:                               # 윗변 = 막대 폭 대부분이 채워지는 첫 행(붙은 점·cap은 폭이 모자란다)
            cover = conn[:, a_ - x_from:b_ - x_from + 1].mean(1)
            full = np.where(cover >= 0.85)[0]
            if len(full):
                h[a_:b_ + 1] = base - int(full[0]) + 1
        out += final
    return out, h, clean


def _floating_base(ink, ax: Axis):
    """x축에 닿지 않는 막대(예: y축이 음수까지 내려간 그림): 막대들의 공통 아랫변 행 + 1."""
    H, W = ink.shape
    bottoms, xs = [], []
    for x in range(ax.x1 + 3, min(W, ax.right)):
        n, s_, e_ = _longest_run(ink[ax.top:ax.base - 2, x])
        if n >= 0.05 * (ax.base - ax.top):
            bottoms.append(ax.top + e_)
            xs.append(x)
    if len(bottoms) < 10:
        return None
    bottoms, xs = np.array(bottoms), np.array(xs)
    vals, cnt = np.unique(bottoms, return_counts=True)
    b = int(vals[np.argmax(cnt)])
    if cnt.max() < 0.3 * len(bottoms) or b >= ax.base - 3:
        return None
    # 막대라면 같은 아랫변을 가진 열이 넓게(막대 폭) 이어져야 한다 — 점 그래프의 오차선은 가늘다
    on = np.abs(bottoms - b) <= 1
    widest = max((len(g) for g in _group(xs[on].tolist())), default=0)
    if widest < max(8, 0.03 * (ax.right - ax.x1)):
        return None
    return b + 1


def _top_of_bar(s, e, h, gray, base, axis_lw=2.0):
    """막대 윗변의 값 위치(행, 소수). 배경→첫 잉크 행의 부분 덮임으로 바깥 경계를 소수 단위로 구하고,
    몸통과 색이 다른 테두리 선이 있으면 그 두께의 중심(= matplotlib·Prism의 실제 값 위치)을 쓴다."""
    w = e - s + 1
    core = np.arange(s + max(1, w // 5), e - max(1, w // 5) + 1)
    if len(core) == 0:
        core = np.arange(s, e + 1)
    tops = base - h[core] + 1
    t = int(np.median(tops))
    xs = [x for x, tx in zip(core, tops) if abs(tx - t) <= 1]
    if not xs:
        return t - 0.5, t
    xs = xs[:: max(1, len(xs) // 15)]
    est = []
    Hh = gray.shape[0]
    for x in xs:
        tx = int(base - h[x] + 1)
        L = gray[:, x]
        # 질량 보존 방식의 소수 경계: 흐린(확대·JPEG) 경계도 덮인 양의 합으로 위치를 구한다
        bg = float(np.median(L[max(0, tx - 9):max(1, tx - 4)])) if tx >= 5 else 255.0
        inner = float(L[tx:min(Hh, tx + 8)].min())
        if bg - inner < 25:
            continue
        lim = min(base, tx + 60)
        y = max(0, tx - 4)
        outer = 0.0
        while y < lim and L[y] > inner + 12:
            outer += float(np.clip((bg - L[y]) / (bg - inner), 0, 1))
            y += 1
        core_start = y
        while y < lim and L[y] <= inner + 12:
            y += 1
        core_end = y
        b_out = core_start - 0.5 - outer
        body_rows = L[min(lim, core_end + 3):min(base, core_end + 11)]
        if core_end < lim and len(body_rows) >= 3 and float(np.median(body_rows)) - inner > 45:
            body = float(np.median(body_rows))
            inner_c = 0.0
            yy = core_end
            while yy < min(base, core_end + 8) and L[yy] < body - 5:
                inner_c += float(np.clip((body - L[yy]) / (body - inner), 0, 1))
                yy += 1
            tk = outer + (core_end - core_start) + inner_c
            est.append(b_out + tk / 2.0)
        elif inner < 60:                                    # 검은 막대: 테두리 두께를 구분할 수 없음
            est.append(b_out + min(4.0, 0.4 * axis_lw))
        else:
            est.append(b_out)
    if not est:
        return t - 0.5, t
    return float(np.median(est)), t


def _upper_error(xc_lo, xc_hi, t_top, ink, bar_w):
    """막대 윗변(t_top) 위로 이어지는 가는 세로선을 따라가 cap(가로 짧은 선)의 중심 행을 찾는다.
    cap 후보 = 선 좌우의 얇은 가로 줄 묶음(고르기는 _pick_cap)."""
    H, W = ink.shape
    if t_top < 4:
        return None
    # 오차선은 막대 한가운데에 있다: 가운데 근처에서 위로 가장 길게 이어진 열(옆에 겹친 점에 끌려가지 않게)
    mid = (xc_lo + xc_hi) / 2.0
    near = [c for c in range(xc_lo, xc_hi + 1) if abs(c - mid) <= max(2.0, 0.08 * bar_w)]
    up = []
    for c in near:
        y = t_top - 1
        while y >= 1 and (ink[y, c] or ink[y - 1, c]):
            y -= 1
        up.append(t_top - 1 - y)
    if max(up) < 3:
        return None
    cols = [c for c, u in zip(near, up) if u >= max(up) - 1]
    x = min(cols, key=lambda c: abs(c - np.mean(cols)))
    y = t_top - 1
    gap = 0
    top = None
    while y >= 0:
        if ink[y, x]:
            top = y
            gap = 0
        else:
            gap += 1
            if gap > 1:
                break
        y -= 1
    if top is None or t_top - top < 3:
        return None
    rows = []
    for y in range(top, t_top - 2):                       # 윗변 바로 위 2줄은 윗변의 번짐일 수 있다
        l_ = r_ = x
        while l_ - 1 >= 0 and ink[y, l_ - 1]:
            l_ -= 1
        while r_ + 1 < W and ink[y, r_ + 1]:
            r_ += 1
        rows.append((y, r_ - l_ + 1, l_, r_))
    if not rows:
        return None
    line_w = float(np.percentile([r[1] for r in rows], 15))      # 세로선 폭(가장 좁은 줄들)
    capish = [r for r in rows if r[1] >= max(line_w + 3, 1.8 * line_w) and r[1] <= 1.6 * bar_w
              and (x - r[2]) >= 2 and (r[3] - x) >= 2]
    line_rows = [r for r in rows if r[1] <= line_w + 2]
    xl = float(np.median([(r[2] + r[3]) / 2.0 for r in line_rows])) if line_rows else float(x)
    cands = []
    for g in _group([r[0] for r in capish]):              # 위에서부터
        rr = [r for r in capish if r[0] in g]
        widths = [r[1] for r in rr]
        left = float(np.min([xl - r[2] for r in rr]))
        right = float(np.min([r[3] - xl for r in rr]))
        sym = abs(left - right) <= max(2.0, 0.3 * max(left, right))
        thin = len(g) <= 0.5 * np.median(widths)
        cands.append({"row": (g[0] + g[-1]) / 2.0, "left": left, "right": right, "sym": sym, "thin": thin})
    # cap이 없을 때: 가는 선이 끊기지 않고 이어지는 끝
    y_end = t_top
    for y_, w_, _l, _r in reversed(rows):
        if w_ > line_w + 2:
            break
        y_end = y_
    return {"x": x, "cands": cands, "line_end": y_end - 0.5, "top": top - 0.5}


def _pick_cap(info):
    """cap 선택 → (행, 확실 여부). 얇은 가로 줄 중 가장 넓은 것(위에 붙은 별표·글자는 cap보다 좁다).
    다른 후보보다 뚜렷이 넓고 좌우 대칭이면 '확실'. cap이 없으면 이어진 선의 맨 위('확인 필요')."""
    if info is None:
        return None, False
    thin = sorted((c for c in info["cands"] if c["thin"]), key=lambda c: -(c["left"] + c["right"]))
    if thin:
        w = [c["left"] + c["right"] for c in thin]
        clear = len(w) == 1 or w[0] >= 1.3 * w[1]
        return thin[0]["row"], bool(thin[0]["sym"] and clear)
    return info["top"], False


def _find_points(ink, dark, ax: Axis):
    """막대가 없을 때: 표식(원·사각) + 세로 오차선."""
    from scipy import ndimage
    H, W = ink.shape
    sub = np.zeros_like(ink, dtype=bool)
    y0, y1 = max(0, ax.top - 2), ax.base - 2
    x0, x1 = ax.x1 + 3, min(W, ax.right)
    sub[y0:y1, x0:x1] = ink[y0:y1, x0:x1]
    lab, n = ndimage.label(sub, structure=np.ones((3, 3), bool))
    items = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        y, x = sl[0].start, sl[1].start
        h, w = sl[0].stop - y, sl[1].stop - x
        area = int((lab[sl] == i).sum())
        if area < 12 or w > 0.3 * (x1 - x0):
            continue
        widths = (lab[y:y + h, x:x + w] == i).sum(1)
        thick = widths >= max(4, 0.5 * widths.max())
        runs = [(s, e) for s, e in _runs(thick) if e - s + 1 >= 3]
        if not runs:
            continue
        s, e = max(runs, key=lambda r: (r[1] - r[0]) * widths[r[0]:r[1] + 1].mean())
        if (e - s + 1) < 0.5 * widths[s:e + 1].max():   # 둥근 표식이 아님(cap 등)
            continue
        mean_r = y + (s + e) / 2.0
        cols = np.where((lab[y + s:y + e + 1, x:x + w] == i).any(0))[0]
        xc = x + (cols.min() + cols.max()) / 2.0
        err = None
        if s > 1:
            top_rows = widths[:s]
            nz = np.where(top_rows > 0)[0]
            if len(nz):
                caps = [k for k in nz if top_rows[k] >= 3 + np.median(top_rows[nz])]
                err = y + (np.mean(_group(caps)[0]) if caps else nz[0] - 0.5)
        items.append(Item(int(x), int(x + w - 1), float(xc), float(mean_r),
                          None if err is None else float(err), "point"))
    items.sort(key=lambda it: it.xc)
    return items


def _x_labels(im, ax: Axis, items):
    if not HAS_OCR or not items:
        return
    W, H = im.size
    y0 = ax.base_bottom + 3
    y1 = min(H, y0 + max(30, int(0.18 * (ax.base - ax.top))))
    if y1 - y0 < 8:                                       # 축이 그림 맨 아래에 붙어 이름이 잘린 그림
        return
    box = (max(0, ax.x0 - 10), y0, W, y1)
    crop = im.convert("L").crop(box)
    f = float(min(4.0, 6000.0 / max(1, crop.width)))
    big = crop.resize((int(crop.width * f), int(crop.height * f)), Image.LANCZOS)
    try:
        d = pytesseract.image_to_data(big, config="--psm 6", output_type=pytesseract.Output.DICT)
    except Exception:  # pragma: no cover
        return
    words = []
    for i, t in enumerate(d["text"]):
        t = (t or "").strip()
        if not t or float(d["conf"][i]) < 20:
            continue
        xc = box[0] + (d["left"][i] + d["width"][i] / 2) / f
        yc = box[1] + (d["top"][i] + d["height"][i] / 2) / f
        words.append((yc, xc, t))
    for it in items:
        half = max((it.x1 - it.x0) / 2 + 6, 10)
        ws = sorted([w for w in words if abs(w[1] - it.xc) <= half], key=lambda w: (round(w[0] / 6), w[1]))
        it.label = " ".join(w[2] for w in ws)[:40]


# ---------------------------------------------------------------------------
# 0. 여러 패널(A·B·C…)이 한 이미지에 있을 때 패널 나누기
# ---------------------------------------------------------------------------
def find_panels(data: bytes) -> list[tuple[int, int, int, int]]:
    """y축(세로선)과 그 아래 끝에서 오른쪽으로 뻗은 x축(가로선) 쌍을 찾아 패널별 자를 영역(원본 px)."""
    im = Image.open(io.BytesIO(data)).convert("L")
    g = np.asarray(im).astype(np.int16)
    H, W = g.shape
    min_v = max(25, int(0.12 * H))
    light = g < 215
    panels = []
    for thr in (170, 215):                                    # 옅은 회색 축까지
        line = g < thr
        axes = [(x, s_, e_) for x in range(W) for s_, e_ in _runs(line[:, x]) if e_ - s_ + 1 >= min_v]
        groups = []                                           # 가까운 열(같은 축선의 두께)끼리 묶기
        for x, s_, e_ in axes:
            for gr in groups:
                if x - gr["x1"] <= 2 and abs(s_ - gr["s"]) <= 6 and abs(e_ - gr["e"]) <= 6:
                    gr["x1"] = x
                    break
            else:
                groups.append({"x0": x, "x1": x, "s": s_, "e": e_})
        for gr in groups:
            if gr["x1"] - gr["x0"] > max(12, 0.03 * W):
                continue
            y_b, best, at = gr["e"], 0, gr["e"]
            for y in range(max(0, y_b - 8), min(H, y_b + 4)):
                end = _xline(line[y, gr["x0"]:], gr["x1"] - gr["x0"], 0.02 * W) + 1
                if end > best:
                    best, at = end, y
            # x축이 왼쪽으로 더 이어지면 이 세로선은 y축이 아니라 막대 옆면이다
            if best >= max(30, 0.12 * W) and _runs_left(light, gr["x0"], at, at) <= max(26, 0.06 * best):
                inner = g[gr["s"]:y_b, gr["x1"]:gr["x0"] + best]
                if thr > 170 and (inner > 235).mean() < 0.3:
                    continue                                  # 현미경 사진 등: 바탕이 비어 있지 않다
                panels.append({"x": gr["x0"], "xr": gr["x0"] + best, "top": gr["s"], "bottom": y_b})
    # 막대 옆선 등 오검출 제거: 다른 패널 안에 있거나 같은 바닥을 나눠 쓰는 '축'은 버린다(왼쪽 것이 진짜)
    keep = []
    for p_ in sorted(panels, key=lambda p_: (p_["x"], p_["top"])):
        inside = any(q["x"] - 6 <= p_["x"] <= q["xr"] and (abs(p_["bottom"] - q["bottom"]) <= 10 or
                     q["top"] - 10 <= p_["top"] and p_["bottom"] <= q["bottom"] + 10) for q in keep)
        twin = next((q for q in keep if abs(q["x"] - p_["x"]) <= 12 and abs(q["bottom"] - p_["bottom"]) <= 10), None)
        if twin:                                              # 같은 축선의 다른 열: 번진 열은 짧게 끊길 수 있으니 긴 쪽을 쓴다
            twin["top"], twin["xr"] = min(twin["top"], p_["top"]), max(twin["xr"], p_["xr"])
        elif not inside:
            keep.append(p_)
    keep.sort(key=lambda p_: (p_["top"] // max(1, int(0.2 * H)), p_["x"]))
    boxes = []
    for p_ in keep:
        h_ = p_["bottom"] - p_["top"]
        left_lim = max([q["xr"] + 4 for q in keep if q is not p_ and q["xr"] < p_["x"]
                        and not (q["bottom"] < p_["top"] or q["top"] > p_["bottom"])], default=0)
        x0 = max(left_lim, int(p_["x"] - max(60, 0.45 * (p_["xr"] - p_["x"]))))
        y0 = max(0, int(p_["top"] - 0.12 * h_))
        x1 = min(W, int(p_["xr"] + 12))
        below = [q["top"] for q in keep if q["top"] > p_["bottom"] and not (q["xr"] < p_["x"] or q["x"] > p_["xr"])]
        y1 = min(H, int(p_["bottom"] + 0.3 * h_), *(int(t_ - 0.12 * h_) for t_ in below)) if below else min(H, int(p_["bottom"] + 0.3 * h_))
        boxes.append((x0, y0, x1, y1))
    return boxes


def crop_bytes(data: bytes, box) -> bytes:
    im = Image.open(io.BytesIO(data)).convert("RGB").crop(box)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def panels_overlay(data: bytes, boxes) -> bytes:
    im = Image.open(io.BytesIO(data)).convert("RGB")
    d = ImageDraw.Draw(im)
    fs = max(14, round(im.width / 35))
    fnt = _font(fs)
    for i, b in enumerate(boxes, start=1):
        d.rectangle(b, outline=(37, 99, 235), width=max(2, im.width // 400))
        d.rounded_rectangle([b[0] + 4, b[1] + 4, b[0] + 4 + fs * 1.6, b[1] + 4 + fs * 1.4], radius=6, fill=(15, 31, 61))
        d.text((b[0] + 4 + fs * 0.45, b[1] + 4 + fs * 0.1), str(i), fill="white", font=fnt)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 3. 전체
# ---------------------------------------------------------------------------
def analyze(data: bytes, manual_range: tuple | None = None) -> Result:
    """manual_range = (가장 아래 눈금 값, 가장 위 눈금 값, log 여부) — OCR 실패 시 화면에서 받은 값."""
    msgs: list = []
    im, rgb, gray, sat, up = _load(data)
    dark = gray < 120
    ink = (gray < 225) | (sat > 45)
    ax = _axis_of(gray, msgs)
    if ax is None:
        return Result(False, None, [], msgs, size=im.size)
    ax.up = up
    if manual_range is not None:
        if len(manual_range) == 5:
            # Pixel positions entered in original-image coordinates; analysis may upscale.
            low_y, low_value, high_y, high_value, is_log = manual_range
            ok = calibrate_two_points(ax, float(low_y) * up, float(low_value),
                                      float(high_y) * up, float(high_value), bool(is_log))
        else:
            ok = calibrate_manual(ax, *manual_range)
        if not ok:
            msgs.append("수동 축 보정 실패: 눈금 또는 지정 좌표·값을 확인하세요.")
    else:
        labels = _ocr_labels(im, ax, msgs)
        if labels or not any("지수 표기" in m for m in msgs):
            own = _tick_labels(gray, ax)
            ax.own = [c["y"] for c in own]
            labels = own + [c for c in labels if all(abs(c["y"] - o["y"]) > 0.5 * o["h"] for o in own)]
        ok = calibrate(ax, labels, msgs) if len(labels) >= 2 else False
        if not ok and len(labels) < 2:
            msgs.append("y축 눈금 숫자를 2개 이상 읽지 못했습니다. 가장 아래·위 눈금 값을 입력하세요.")
    bars, h, clean = _find_bars(ink, dark, rgb, ax)
    if not bars:
        fb = _floating_base(ink, ax)
        if fb is not None:
            import copy
            ax2 = copy.copy(ax)
            ax2.base = fb
            bars, h, clean = _find_bars(ink, dark, rgb, ax2)
            if bars:
                msgs.append("막대가 x축이 아닌 0 위치에서 시작합니다(축이 0 아래까지 그려진 그림).")
                ax.bar_base = fb
    base_row = getattr(ax, "bar_base", ax.base) - 1
    items: list[Item] = []
    for s, e in bars:
        top_r, t_int = _top_of_bar(s, e, h, gray, base_row, ax.x1 - ax.x0 + 1)
        w = e - s + 1
        c_lo, c_hi = s + int(0.25 * w), e - int(0.25 * w)
        info = _upper_error(c_lo, c_hi, t_int, clean, w)
        items.append(Item(s, e, (s + e) / 2.0, top_r, None, "bar"))
        items[-1]._info = info
    for it in items:
        if hasattr(it, "_info"):
            it.err, it.sure = _pick_cap(it._info)
            del it._info
    if not items:
        items = _find_points(ink, dark, ax)
        if items:
            for it in items:
                it.sure = False                            # 상자그림·꺾은선도 여기로 온다: 표시가 평균이라는 보장이 없다
            msgs.append("막대가 없어 점(표식) 그래프로 읽었습니다. 상자그림(중앙값)이면 쓰면 안 됩니다.")
    if not items:
        msgs.append("막대나 점을 찾지 못했습니다.")
    _x_labels(im, ax, items)
    if ax.a is not None:
        for it in items:
            it.mean = ax.value(it.top)
            if it.err is not None:
                it.error = abs(ax.value(it.err) - it.mean)
    if any(it.kind == "bar" and min(it.top, it.top if it.err is None else it.err) <= 8 for it in items):
        for it in items:
            it.sure = False
        msgs.append("막대나 오차 막대가 그림 위쪽 끝에 닿습니다. 그래프가 잘렸을 수 있습니다. 캡처해서 「Figure 값 추출」에 올리세요.")
    if getattr(ax, "doubt", False):
        for it in items:
            it.sure = False
    wid = [it.x1 - it.x0 + 1 for it in items if it.kind == "bar"]
    if wid and max(wid) > 1.5 * min(wid):
        for it in items:
            it.sure = False
        msgs.append("막대 폭이 서로 다릅니다. 막대가 합쳐지거나 나뉘었을 수 있으니 번호를 그림과 비교하세요.")
    uncertain = [i + 1 for i, it in enumerate(items) if it.err is not None and not it.sure]
    if uncertain:
        msgs.append("오차 막대 확인 필요(자동값은 참고용): " + ", ".join(map(str, uncertain)))
    no_err = [i + 1 for i, it in enumerate(items) if it.err is None]
    if no_err and items:
        msgs.append("오차 막대를 찾지 못한 항목: " + ", ".join(map(str, no_err)))
    res = Result(bool(items) and ax.a is not None, ax, items, msgs, size=im.size)
    res.overlay = _overlay(im, ax, items, up)
    return res


def _font(size):
    for name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _overlay(im, ax: Axis, items, up=1) -> bytes:
    o = im.copy().convert("RGB")
    d = ImageDraw.Draw(o)
    lw = max(2, round(o.width / 500))
    fs = max(12, round(o.width / 45))
    fnt = _font(fs)
    d.line([(ax.x1, ax.top), (ax.x1, ax.bottom)], fill=(22, 163, 74), width=lw)
    d.line([(ax.x0, ax.base), (ax.right, ax.base)], fill=(22, 163, 74), width=lw)
    sfnt = _font(max(10, round(fs * 0.75)))
    for r, v, _t in ax.labels:
        d.ellipse([ax.x0 - 4 - lw * 2, r - lw * 2, ax.x0 - 4 + lw * 2, r + lw * 2], outline=(22, 163, 74), width=lw)
        tag = f"{v:g}"
        tw_ = d.textlength(tag, font=sfnt)
        d.rectangle([ax.x1 + 5, r - fs * 0.45, ax.x1 + 9 + tw_, r + fs * 0.45], fill=(220, 252, 231))
        d.text((ax.x1 + 7, r - fs * 0.42), tag, fill=(21, 128, 61), font=sfnt)
    if ax.a is None and len(ax.ticks) >= 2:          # 보정 전: 값을 넣을 가장 아래·위 눈금 표시
        for r, tag in ((max(ax.ticks), "LOW"), (min(ax.ticks), "TOP")):
            tw_ = d.textlength(tag, font=sfnt)
            d.rectangle([ax.x1 + 5, r - fs * 0.45, ax.x1 + 9 + tw_, r + fs * 0.45], fill=(254, 243, 199))
            d.text((ax.x1 + 7, r - fs * 0.42), tag, fill=(180, 83, 9), font=sfnt)
    if getattr(ax, "bar_base", None):
        d.line([(ax.x1, ax.bar_base), (ax.right, ax.bar_base)], fill=(22, 163, 74), width=max(1, lw - 1))
    for i, it in enumerate(items, start=1):
        d.line([(it.x0, it.top), (it.x1, it.top)], fill=(37, 99, 235), width=lw + 1)
        if it.err is not None:
            d.line([(it.xc - (it.x1 - it.x0) / 4, it.err), (it.xc + (it.x1 - it.x0) / 4, it.err)],
                   fill=(220, 38, 38), width=lw + 1)
            d.line([(it.xc, it.err), (it.xc, it.top)], fill=(220, 38, 38), width=max(1, lw - 1))
        tag = str(i)
        tw = d.textlength(tag, font=fnt)
        yb = (it.err if it.err is not None else it.top) - fs - 6
        d.rounded_rectangle([it.xc - tw / 2 - 5, yb - 2, it.xc + tw / 2 + 5, yb + fs + 4], radius=5,
                            fill=(15, 31, 61))
        d.text((it.xc - tw / 2, yb), tag, fill="white", font=fnt)
    if up != 1:
        o = o.resize((o.width // up, o.height // up), Image.LANCZOS)
    buf = io.BytesIO()
    o.save(buf, "PNG")
    return buf.getvalue()


def to_rows(res: Result) -> list[dict]:
    return [{"#": i, "Group": it.label or f"Bar {i}", "Mean": it.mean, "Error (그림 값)": it.error}
            for i, it in enumerate(res.items, start=1)]
