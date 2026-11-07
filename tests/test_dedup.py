"""문헌 중복 제거(dedup.py). SR에서는 다른 논문을 잘못 합치면 문헌을 잃으므로(recall 손실) '합치지 말아야 할 것'을 먼저 지킨다."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dedup import deduplicate_records  # noqa: E402

T1 = "Effects of astaxanthin supplementation on skeletal muscle atrophy in hindlimb-unloaded mice"
T2 = "Lycopene attenuates high-fat diet-induced hepatic steatosis through AMPK activation in rats"


def run(rows):
    kept, removed = deduplicate_records(pd.DataFrame(rows))
    return len(kept), kept, removed


# ── 기존 동작 유지 ─────────────────────────────────────────────
def test_exact_doi_and_title_and_fuzzy_still_merge():
    n, _, _ = run([
        {"title": T1, "doi": "https://doi.org/10.1000/ABC.1", "year": 2020, "abstract": "a"},
        {"title": T1 + ".", "doi": "doi:10.1000/abc.1", "year": 2020, "abstract": ""},
        {"title": T2, "doi": "", "year": 2019, "abstract": "x"},
        {"title": T2.upper(), "doi": "", "year": 2019, "abstract": ""},
    ])
    assert n == 2


def test_winner_keeps_longest_abstract():
    _, kept, _ = run([{"title": T1, "doi": "10.1/x", "year": 2020, "abstract": ""},
                      {"title": T1, "doi": "10.1/x", "year": 2020, "abstract": "long abstract"}])
    assert kept.loc[0, "abstract"] == "long abstract"


# ── 잘못 합치던 경우(문헌 손실) ─────────────────────────────────
def test_shared_supplement_doi_with_different_titles_not_merged():
    """학회 초록집(supplement)은 서로 다른 초록이 같은 DOI를 공유한다."""
    n, _, _ = run([{"title": T1, "doi": "10.1093/suppl.2021", "year": 2021},
                   {"title": T2, "doi": "10.1093/suppl.2021", "year": 2021}])
    assert n == 2


def test_same_title_but_different_dois_not_merged():
    n, _, _ = run([{"title": T1, "doi": "10.1000/a", "year": 2020},
                   {"title": T1, "doi": "10.1000/b", "year": 2021}])
    assert n == 2


def test_short_generic_titles_in_different_years_not_merged():
    n, _, _ = run([{"title": "Erratum", "year": 2018}, {"title": "Erratum", "year": 2021},
                   {"title": "Editorial", "year": 2020}, {"title": "Editorial", "year": 2020}])
    assert n == 3   # 같은 해의 같은 짧은 제목만 합친다


def test_doi_conflict_blocks_transitive_merge():
    """A(doi a)–C(doi 없음)–B(doi b)가 제목으로 이어져도 a≠b면 한 덩어리로 만들지 않는다."""
    n, _, _ = run([{"title": T1, "doi": "10.1000/a", "year": 2020},
                   {"title": T1, "doi": "", "year": 2020},
                   {"title": T1, "doi": "10.1000/b", "year": 2020}])
    assert n == 2


# ── 놓치던 중복 ────────────────────────────────────────────────
def test_pmid_match_across_databases():
    """WoS(PM)·PubMed(PMID)처럼 DOI가 없어도 PMID가 같으면 같은 문헌. 제목 표기가 달라도."""
    n, _, _ = run([{"title": T1, "doi": "", "pmid": "PMID: 31234567", "year": 2020},
                   {"title": "Astaxanthin and muscle atrophy in unloaded mice", "doi": "", "pmid": "31234567", "year": 2020}])
    assert n == 1


def test_embase_accession_is_not_treated_as_pmid():
    n, _, _ = run([{"title": T1, "pmid": "L2005551234", "year": 2020},
                   {"title": T2, "pmid": "L2005551234", "year": 2020}])
    assert n == 2


def test_epub_vs_print_year_fuzzy_match():
    """온라인 선출판(2019)과 인쇄본(2020) 연도가 다른 DB 레코드."""
    n, _, _ = run([{"title": T2, "year": 2019}, {"title": T2.replace("through", "via"), "year": 2020}])
    assert n == 1


def test_greek_letters_accents_and_html_tags():
    n, _, _ = run([
        {"title": "β-Carotene improves <i>in vivo</i> muscle function in aged mice: a randomized study", "year": 2022},
        {"title": "beta-Carotene improves in vivo muscle function in aged mice: a randomized study", "year": 2022},
        {"title": "Café extract reduces adiposity in obese mice fed a high-fat diet for twelve weeks", "year": 2021},
        {"title": "Cafe extract reduces adiposity in obese mice fed a high-fat diet for twelve weeks", "year": 2021},
    ])
    assert n == 2


def test_winner_fills_missing_identifiers_from_duplicates():
    _, kept, _ = run([{"title": T1, "doi": "", "pmid": "", "year": 2020, "abstract": "long abstract here"},
                      {"title": T1, "doi": "10.1000/x", "pmid": "31234567", "year": 2020, "abstract": ""}])
    assert kept.loc[0, "abstract"] == "long abstract here"
    assert kept.loc[0, "doi"] == "10.1000/x" and kept.loc[0, "pmid"] == "31234567"


def test_removed_rows_point_to_kept_record():
    _, kept, removed = run([{"title": T1, "doi": "10.1/x", "year": 2020, "abstract": "long"},
                            {"title": T1, "doi": "10.1/x", "year": 2020, "abstract": ""}])
    assert removed.loc[0, "duplicate_of"] == kept.loc[0, "title"]


def test_no_new_columns_added_to_output():
    kept, removed = deduplicate_records(pd.DataFrame([{"title": T1, "doi": "10.1/x", "year": 2020, "abstract": ""}] * 2))
    assert list(kept.columns) == ["title", "doi", "year", "abstract"]
    assert list(removed.columns) == ["title", "doi", "year", "abstract", "duplicate_of"]


def test_nan_fields_from_excel_import():
    n, _, _ = run([{"title": T1, "doi": float("nan"), "pmid": float("nan"), "year": float("nan"), "abstract": float("nan")},
                   {"title": T1, "doi": "10.1/x", "pmid": 31234567, "year": 2020.0, "abstract": "a"}])
    assert n == 1


# ── 추가 경계 사례 ──────────────────────────────────────────────
def test_korean_and_english_titles_with_same_doi_merge():
    """KCI(한글 제목)와 PubMed(영문 제목)에 같은 DOI로 실린 같은 논문."""
    n, _, _ = run([{"title": "고지방식이 비만 마우스에서 라이코펜의 간지방 개선 효과", "doi": "10.3746/jkfn.2020.49.1.1", "year": 2020},
                   {"title": T2, "doi": "https://doi.org/10.3746/JKFN.2020.49.1.1", "year": 2020}])
    assert n == 1


def test_short_titles_same_year_different_journals_not_merged():
    n, _, _ = run([{"title": "Editorial", "year": 2020, "journal": "Nutrients"},
                   {"title": "Editorial", "year": 2020, "journal": "Food Chemistry"}])
    assert n == 2


def test_same_long_title_years_far_apart_not_merged():
    """같은 제목의 시리즈·개정판(예: 5년 뒤 재조사)은 다른 문헌."""
    n, _, _ = run([{"title": T1, "year": 2015}, {"title": T1, "year": 2020}])
    assert n == 2


def test_url_encoded_doi():
    n, _, _ = run([{"title": T1, "doi": "https://doi.org/10.1000%2Fabc.1", "year": 2020},
                   {"title": T1 + " (abstract)", "doi": "10.1000/abc.1", "year": 2020}])
    assert n == 1
