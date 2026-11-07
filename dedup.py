from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
import html
import re
import unicodedata
from urllib.parse import unquote

import pandas as pd
from rapidfuzz.fuzz import token_set_ratio

from utils import normalize_doi, normalize_title, normalize_text, safe_year

FUZZY_TITLE_THRESHOLD = 97.4
SHORT_TITLE_WORDS = 5          # 'Erratum', 'Editorial', 'Letter to the editor' 같은 제목은 같은 해·같은 저널일 때만 합친다
DOI_TITLE_MIN_SIMILARITY = 50  # 같은 DOI라도 같은 문자 체계의 제목이 이보다 다르면(학회 초록집 공유 DOI) 합치지 않는다
_GREEK = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "κ": "kappa", "λ": "lambda",
          "μ": "mu", "ω": "omega", "τ": "tau", "θ": "theta", "σ": "sigma"}


def _clean_title(value: object) -> str:
    """HTML 태그·엔티티 제거, 그리스 문자 → 이름, 악센트 제거(café → cafe) 후 소문자."""
    text = normalize_text(value)
    text = re.sub(r"<[^>]{1,20}>", "", html.unescape(text))
    text = "".join(_GREEK.get(ch, ch) for ch in text)
    text = "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))
    return unicodedata.normalize("NFC", text)


def _title_words(value: object) -> str:
    return " ".join(re.findall(r"[0-9a-z가-힣]+", _clean_title(value)))


def _title_key(value: object) -> str:
    return normalize_title(_clean_title(value))


def _doi(value: object) -> str:
    text = normalize_text(value)
    return normalize_doi(unquote(text) if "%2f" in text else text)


def _pmid(value: object) -> str:
    """PubMed ID만(숫자 1–8자리). Embase 'L2005551234' 같은 다른 DB 번호는 버린다. Excel 숫자 31234567.0 허용."""
    text = re.sub(r"^\s*pmid\s*:?\s*", "", normalize_text(value))
    text = re.sub(r"\.0$", "", text)
    return text if re.fullmatch(r"\d{1,8}", text) else ""


def _blank(v: object) -> bool:
    return v is None or (isinstance(v, float) and pd.isna(v)) or not str(v).strip() or str(v).strip().lower() == "nan"


class _UnionFind:
    """식별자 충돌을 막는 union-find: 두 덩어리가 서로 다른 DOI(또는 PMID)를 가지면 합치지 않는다
    (A(doi a)–C(없음)–B(doi b)처럼 제목으로 이어져 서로 다른 논문이 한 덩어리가 되는 것 방지)."""

    def __init__(self, n: int, dois: list[str] | None = None, pmids: list[str] | None = None) -> None:
        self.parent = list(range(n))
        self.ids = [({d} if d else set(), {p} if p else set())
                    for d, p in zip(dois or [""] * n, pmids or [""] * n)]

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return True
        (da, pa), (db, pb) = self.ids[ra], self.ids[rb]
        if (da and db and not da & db) or (pa and pb and not pa & pb):
            return False
        self.parent[rb] = ra
        self.ids[ra] = (da | db, pa | pb)
        return True


def deduplicate_records(df: pd.DataFrame, progress_callback=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    if df.empty:
        return df.copy(), df.copy()

    work = df.copy().reset_index(drop=True)
    if progress_callback:
        progress_callback("준비", 0, max(len(work), 1))
    orig_cols = list(work.columns)
    for col in ("doi", "title", "abstract", "year"):
        if col not in work.columns:
            work[col] = ""

    work["_doi_key"] = work["doi"].map(_doi)
    work["_pmid_key"] = work["pmid"].map(_pmid) if "pmid" in work.columns else ""
    work["_title_key"] = work["title"].map(_title_key)
    work["_title_words"] = work["title"].map(_title_words)
    work["_year_key"] = work["year"].map(safe_year)
    work["_journal_key"] = work["journal"].map(_title_key) if "journal" in work.columns else ""
    work["_abstract_len"] = work["abstract"].map(lambda v: 0 if _blank(v) else len(str(v)))

    uf = _UnionFind(len(work), work["_doi_key"].tolist(), work["_pmid_key"].tolist())
    words = work["_title_words"].tolist()
    years = work["_year_key"].tolist()
    journals = work["_journal_key"].tolist()

    def _hangul(t: str) -> bool:
        return bool(re.search(r"[가-힣]", t))

    def same_doi_ok(i: int, j: int) -> bool:
        a, b = words[i], words[j]
        if not a or not b or _hangul(a) != _hangul(b):   # 한글 제목 vs 영문 제목(KCI–PubMed)은 DOI를 믿는다
            return True
        return token_set_ratio(a, b) >= DOI_TITLE_MIN_SIMILARITY

    def same_title_ok(i: int, j: int) -> bool:
        yi, yj = years[i], years[j]
        if len(words[i].split()) <= SHORT_TITLE_WORDS:
            if not (yi and yi == yj):
                return False
            return not (journals[i] and journals[j] and journals[i] != journals[j])
        return not (yi and yj and abs(int(yi) - int(yj)) > 1)   # 온라인 선출판·인쇄본 1년 차이까지

    # 1) 같은 PMID(가장 확실) → 2) 같은 DOI(초록집 공유 DOI 제외) → 3) 같은 정규화 제목
    for key_col, ok in (("_pmid_key", None), ("_doi_key", same_doi_ok), ("_title_key", same_title_ok)):
        seen: dict[str, list[int]] = defaultdict(list)
        for idx, key in enumerate(work[key_col].tolist()):
            if not key:
                continue
            for prev in seen[key]:
                if ok is None or ok(idx, prev):
                    if uf.union(prev, idx):
                        break
            seen[key].append(idx)

    # One representative from each exact cluster is used for strict fuzzy
    # matching of title variants from different databases.
    exact_groups: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(work)):
        exact_groups[uf.find(idx)].append(idx)
    representatives = [
        max(indices, key=lambda i: int(work.at[i, "_abstract_len"]))
        for indices in exact_groups.values()
    ]

    by_year: dict[str, list[int]] = defaultdict(list)
    for idx in representatives:
        year = work.at[idx, "_year_key"]
        if year and len(words[idx]) >= 20:
            by_year[year].append(idx)

    # Strict fuzzy title matching within the same year and against the next year
    # (epub vs print). Titles are length-sorted so only pairs within the 0.65
    # length-ratio rule are compared; each pair is compared once.
    def scan(left_ids: list[int], right_ids: list[int], same: bool) -> None:
        r_lens = [len(words[j]) for j in right_ids]
        for pos, left in enumerate(left_ids):
            ll = len(words[left])
            lo = bisect_left(r_lens, ll * 0.65)
            hi = bisect_right(r_lens, ll / 0.65)
            start = max(lo, pos + 1) if same else lo
            for k in range(start, hi):
                right = right_ids[k]
                if token_set_ratio(words[left], words[right], score_cutoff=FUZZY_TITLE_THRESHOLD):
                    uf.union(left, right)

    year_list = sorted(by_year)
    total_groups = max(len(year_list), 1)
    by_len = {y: sorted(by_year[y], key=lambda i: (len(words[i]), i)) for y in year_list}
    for group_no, y in enumerate(year_list, start=1):
        scan(by_len[y], by_len[y], True)
        nxt = str(int(y) + 1)
        if nxt in by_len:
            scan(by_len[y], by_len[nxt], False)
        if progress_callback:
            progress_callback("유사 제목 확인", group_no, total_groups)

    if progress_callback:
        progress_callback("중복 그룹 정리", 1, 1)

    clusters: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(work)):
        clusters[uf.find(idx)].append(idx)

    keep_indices: list[int] = []
    removed_indices: list[int] = []
    duplicate_of: dict[int, int] = {}
    for indices in clusters.values():
        def rank(i: int):
            return (int(work.at[i, "_abstract_len"]), bool(work.at[i, "_doi_key"]), len(str(work.at[i, "title"])), -i)
        winner = max(indices, key=rank)
        keep_indices.append(winner)
        others = sorted((i for i in indices if i != winner), key=rank, reverse=True)
        for i in others:
            duplicate_of[i] = winner
        # 대표 문헌의 빈 칸(DOI·PMID·저널 등)은 중복 레코드에서 채운다
        for col in orig_cols:
            if _blank(work.at[winner, col]):
                donor = next((i for i in others if not _blank(work.at[i, col])), None)
                if donor is not None:
                    work.at[winner, col] = work.at[donor, col]
        removed_indices.extend(others)

    clean_cols = [c for c in work.columns if not c.startswith("_") and (c in orig_cols or c in ("doi", "title", "abstract", "year"))]
    clean_cols = [c for c in orig_cols if c in clean_cols] + [c for c in clean_cols if c not in orig_cols]
    kept = work.loc[sorted(keep_indices), clean_cols].reset_index(drop=True)
    removed = work.loc[sorted(removed_indices), clean_cols].reset_index(drop=True)
    removed["duplicate_of"] = [work.at[duplicate_of[i], "title"] for i in sorted(removed_indices)]

    if "year" in kept.columns:
        kept["_year_sort"] = pd.to_numeric(kept["year"], errors="coerce")
        kept = kept.sort_values("_year_sort", na_position="last", kind="stable").drop(columns="_year_sort").reset_index(drop=True)
    if progress_callback:
        progress_callback("완료", 1, 1)
    return kept, removed


def screening_export(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "순번": range(1, len(df) + 1),
        "연도": df.get("year", ""),
        "제목": df.get("title", ""),
        "초록": df.get("abstract", ""),
    })
