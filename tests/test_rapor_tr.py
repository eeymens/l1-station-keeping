"""Türkçe TÜBİTAK raporu (paper/rapor_tr): sayılar ve tablolar paper/generated ile
eşzamanlı, biçim çevirisi doğru, kaynakça tutarlı."""

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RAPOR = ROOT / "paper" / "rapor_tr"


def _mod():
    spec = importlib.util.spec_from_file_location(
        "rapor_tr_assets", ROOT / "scripts" / "25_rapor_tr_assets.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize("en,tr", [
    ("1.12", "1{,}12"), ("1{,}491{,}539", "1.491.539"), ("384\\,400", "384.400"),
    ("0\\,\\%", "\\%0"), ("98\\,\\%", "\\%98"), ("50k", "50~bin"), ("2.95M", "2{,}95~milyon"),
    ("$0.110 \\pm 0.007$", "$0{,}110 \\pm 0{,}007$"), ("6\\times10^{-14}", "6\\times10^{-14}"),
])
def test_tr_numbers(en, tr):
    assert _mod().tr_numbers(en) == tr


def test_untranslated_word_is_an_error():
    with pytest.raises(ValueError):
        _mod().tr_value("x", "seven")


def test_generated_turkish_files_are_in_sync(tmp_path):
    """numbers_tr.tex ve tab_*_tr.tex, paper/generated'dan yeniden üretilince aynı."""
    m = _mod()
    m.OUT = tmp_path
    m.numbers()
    for f in (m.tab_main, m.tab_mismatch, m.tab_phase8, m.tab_lstm_check, m.tab_moon,
              m.tab_k3, m.tab_missions, m.tab_ratio, m.tab_robust, m.tab_lagrange,
                  m.tab_phase10):
        f()
    made = sorted(p.name for p in tmp_path.glob("*.tex"))
    assert made == sorted(p.name for p in (RAPOR / "generated").glob("*.tex"))
    for name in made:
        assert (tmp_path / name).read_text() == (RAPOR / "generated" / name).read_text(), name


def _bib(path):
    text = path.read_text()
    out = {}
    for key, body in re.findall(r"@\w+\{(\w+),(.*?)\n\}", text, re.S):
        out[key] = re.search(r"year\s*=\s*\{(\d+)\}", body).group(1)
    return out


def test_bibliography_consistent_and_all_cited():
    tr, en = _bib(RAPOR / "kaynaklar.bib"), _bib(ROOT / "paper" / "references.bib")
    for k, year in tr.items():
        if k in en:
            assert en[k] == year, k
    tex = (RAPOR / "rapor_tr.tex").read_text()
    tex += "".join(p.read_text() for p in (RAPOR / "generated").glob("*.tex"))
    cited = {k.strip() for g in re.findall(r"\\(?:parencite|textcite|cite)\{([^}]*)\}", tex)
             for k in g.split(",")}
    assert cited == set(tr), (cited ^ set(tr))


def test_report_uses_no_english_macro_words():
    """Türkçe metinde çekim eki gerektiren İngilizce kelime makroları kullanılmıyor."""
    tex = (RAPOR / "rapor_tr.tex").read_text()
    for name in ("kThreeFreshDomWord", "kThreeFreshNdWord", "moDrmRecAgnAbove", "lcWalkTop"):
        assert f"\\{name}" not in tex


def test_no_todo_left_in_report():
    """Teslim edilecek raporda kırmızı TODO notu kalmamalı (tanımlar hariç)."""
    text = (RAPOR / "rapor_tr.tex").read_text(encoding="utf-8")
    uses = [line for line in text.splitlines()
            if ("\\todo{" in line or "\\todoin{" in line) and "newcommand" not in line]
    assert uses == []
