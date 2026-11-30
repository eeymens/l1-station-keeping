"""TÜBİTAK 2204-A Türkçe raporu için sayılar, tablolar ve şekiller.

Hiçbir sayı burada yeniden hesaplanmaz ya da elle yazılmaz. Script,
``scripts/11_paper_assets.py``'nin ürettiği dosyaları Türkçe biçime çevirir:

    paper/generated/numbers.tex  ->  paper/rapor_tr/generated/numbers_tr.tex
    paper/generated/tab_*.tex    ->  paper/rapor_tr/generated/tab_*_tr.tex

Çeviri yalnızca biçimdir: ondalık nokta -> virgül, binlik ayırıcı -> nokta,
"%5" -> "%5" (yüzde işareti başa), "50k" -> "50 bin", sabit kelime ve başlık
çevirileri. Bilinmeyen bir İngilizce kelime ya da değişmiş bir İngilizce tablo
başlığı görülürse script hata verir; böylece İngilizce tablo değişip Türkçesi
eskimiş kalamaz.

Şekiller (``paper/rapor_tr/figures/``) aynı CSV'lerden, 11_paper_assets.py'deki
şekillerle aynı veriyle ama Türkçe etiketlerle ve 12 punto yazıyla çizilir.

Depo kökünden, 11_paper_assets.py'den sonra çalıştır (~10 s):
    python scripts/25_rapor_tr_assets.py
"""

import csv
import hashlib
import json
import os
import re
from pathlib import Path

os.environ.setdefault("SOURCE_DATE_EPOCH", "0")      # byte-stable figure PDFs

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "paper" / "generated"
OUT = ROOT / "paper" / "rapor_tr" / "generated"
FIG = ROOT / "paper" / "rapor_tr" / "figures"
EXP = ROOT / "experiments"

# ---------------------------------------------------------------- sayı biçimi
_PLACE = "\x00"


def tr_numbers(s):
    """İngilizce sayı yazımını Türkçeye çevir (metindeki tüm sayılar için)."""
    s = s.replace("{,}", _PLACE)                         # 1{,}491{,}539 binlik
    s = re.sub(r"(?<=\d)\\,(?=\d{3}(?!\d))", _PLACE, s)  # 384\,400 binlik
    s = re.sub(r"(?<=\d)\.(?=\d)", "{,}", s)             # 1.12 -> 1{,}12
    s = s.replace(_PLACE, ".")                           # binlik -> nokta
    # yüzde: "0\,\%" -> "\%0" (Türkçede işaret sayıdan önce gelir)
    s = re.sub(r"(\d[\d.]*(?:\{,\}\d+)?)\\,\\%", r"\\%\1", s)
    # 50k -> 50~bin, 3M -> 3~milyon, 2{,}95M -> 2{,}95~milyon
    s = re.sub(r"(\d(?:\{,\}\d+)?)k\b", r"\1~bin", s)
    s = re.sub(r"(\d(?:\{,\}\d+)?)M\b", r"\1~milyon", s)
    return s


# Makro değerlerinde geçen İngilizce kelimeler (tam kelime eşleşmesi).
WORDS = {"four": "dört", "one": "bir", "two": "iki", "three": "üç", "five": "beş",
         "zero": "sıfır", "all": "tümü", "and": "ve"}

# Çeviriden sonra kalmasına izin verilen özel adlar ve Türkçe kelimeler.
PROPER = {"SOHO", "WIND", "ACE", "JWST", "LQR", "LQI", "Bias", "Harmonic", "PPO", "DQN",
          "EKF", "BEKF", "LQG", "Floquet",
          "DR", "MEM", "RES", "LSTM", "M", "L", "Ay", "km", "m", "s", "d", "halo",
          "Lissajous"}
TURKISH = set(WORDS.values()) | {
    "bin", "milyon", "ortası", "manevra", "başına", "yıl", "evet", "hayır", "günde", "kayıp",
    "Kontrolsüz", "koşu", "tohum", "doğrusal", "kübik", "domine", "klasik", "en",
    "ucuz", "Ay", "bu", "çalışma", "bütçe", "tutma", "ort", "geniş", "çevresinde", "Tutma",
    "Toparlanma", "ortalama", "std", "Yalnız", "Tüm", "hatalar", "Modellenmemiş", "kuvvet",
    "Başlangıç", "tutulan", "doy", "gün", "yıl", "AB", "önde", "arkada", "kararlı", "Routh",
    "s", "ham", "Dünya", "son"}

_ALLOWED = PROPER | TURKISH


def _words(s):
    """Matematik ve komutlar çıkarıldıktan sonra kalan kelimeler."""
    s = re.sub(r"\$[^$]*\$", " ", s)
    s = re.sub(r"\\(?:cite|textcite|parencite)\{[^}]*\}", " ", s)
    s = re.sub(r"\\[A-Za-z]+", " ", s)
    return re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü]+", s)


def check_turkish(s, where):
    bad = sorted({w for w in _words(s) if w not in _ALLOWED})
    if bad:
        raise ValueError(f"{where}: çevrilmemiş kelime(ler) {bad} -- WORDS/TURKISH'e ekle")


def tr_value(name, v):
    v = re.sub(r"\bmid (\d{4})", r"\1 ortası", v)
    v = v.replace("~m/s per burn", "~m/s (manevra başına)")
    v = re.sub(r"\b([A-Za-z]+)\b", lambda m: WORDS.get(m.group(1), m.group(1)), v)
    v = tr_numbers(v)
    # liste ayırıcı: ondalık virgülle karışmasın diye "0{,}09, WIND" -> "0{,}09; WIND"
    v = re.sub(r"(\d), (?=[A-Z])", r"\1; ", v)
    check_turkish(v, f"makro \\{name}")
    return v


def numbers():
    src = (GEN / "numbers.tex").read_text()
    out = ["% scripts/25_rapor_tr_assets.py tarafından paper/generated/numbers.tex'ten "
           "üretildi -- elle düzenleme."]
    n = 0
    for line in src.splitlines():
        m = re.fullmatch(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}", line)
        if not m:
            continue
        name, val = m.groups()
        out.append(rf"\newcommand{{\{name}}}{{{tr_value(name, val)}}}")
        n += 1
    (OUT / "numbers_tr.tex").write_text("\n".join(out) + "\n")
    return n


# ---------------------------------------------------------------- tablolar
def split_table(text):
    """(başlık, gövde satırları, kuyruk) -- başlık \\midrule'a kadar olan kısım."""
    head, rest = text.split("\\midrule\n", 1)
    body, tail = rest.split("\\bottomrule", 1)
    return head, [ln for ln in body.splitlines() if ln.strip()], "\\bottomrule" + tail


def cells(line):
    assert line.rstrip().endswith("\\\\"), line
    return [c.strip() for c in line.rstrip()[:-2].split("&")]


def row(cs):
    return " & ".join(cs) + r" \\"


SECTION = {r"\emph{Holding}": r"\emph{Tutma}", r"\emph{Recovery}": r"\emph{Toparlanma}"}


# Ek tablolarındaki sabit ifadeler (tam hücre ya da hücre içi parça).
PHRASES = [
    (r"^yes$", "evet"), (r"^no$", "hayır"), (r"^cubic$", "kübik"), (r"^linear$", "doğrusal"),
    (r"^dominated \(", "domine ("), (r"^mean \$\\pm\$ std$", r"ort.\\ $\\pm$ s.s."),
    (r"^All errors ", "Tüm hatalar "), (r"^Unmodelled force ", "Modellenmemiş kuvvet "),
    (r"^Start (.*) km: kept$", r"Başlangıç \1 km: tutulan"), (r"\(sat\.\\ ", r"(doy.\\ "),
    (r"^(\d[\d.]*(?:\{,\}\d+)?) days$", r"\1 gün"), (r"^(\d+) years$", r"\1 yıl"),
    (r"^1 AU \(60\\textdegree\{\} ahead/behind\)$", r"1 AB (60\\textdegree{} önde/arkada)"),
    (r"^stable \(Routh", "kararlı (Routh"),
]


def tr_cell(c):
    for pat, rep in PHRASES:
        c = re.sub(pat, rep, c)
    c = re.sub(r"^lost after (\d+) d$", r"\1 günde kayıp", c)
    c = re.sub(r"^\[(.*), (.*)\]$", r"[\1; \2]", c)
    c = tr_numbers(c)
    # "100 / 50 / \%50" -> "\%100 / \%50 / \%50": yüzde her sayıya
    if re.fullmatch(r"(\d+ / )+\\%\d+", c):
        c = " / ".join(rf"\%{v.lstrip(chr(92)).lstrip('%')}" for v in c.split(" / "))
    return c


def tr_line(line):
    for en, tr in SECTION.items():
        line = line.replace(en, tr)
    return line


def _hash(head):
    return hashlib.sha256(head.encode()).hexdigest()[:12]


def table(name, expected, header, transform=None, ncols=None):
    """name: generated/tab_<name>.tex; expected: İngilizce başlığın özeti (hash).

    transform(cells) -> Türkçe hücreler (sütun seçimi); ncols: \\multicolumn
    bölüm satırlarının yeni genişliği."""
    head, body, tail = split_table((GEN / f"tab_{name}.tex").read_text())
    if _hash(head) != expected:
        raise ValueError(f"tab_{name}.tex başlığı değişti ({_hash(head)}); Türkçe başlığı "
                         f"kontrol et ve hash'i güncelle")
    lines = []
    for ln in body:
        s = ln.strip()
        if s in (r"\addlinespace", r"\midrule"):
            lines.append(s)
        elif s.startswith(r"\multicolumn"):
            if ncols:
                s = re.sub(r"^\\multicolumn\{\d+\}", rf"\\multicolumn{{{ncols}}}", s)
            lines.append(tr_line(s))
        else:
            cs = [tr_cell(c) for c in cells(s)]
            if transform:
                cs = transform(cs)
            if cs is None:                      # satır Türkçe tabloya alınmaz
                continue
            lines.append(row(cs))
    while lines and lines[-1] in (r"\addlinespace", r"\midrule"):
        lines.pop()
    # yalnız gövde denetlenir: başlık zaten elle yazılmış Türkçe
    check_turkish(re.sub(r"\\multicolumn\{\d+\}\{[^}]*\}", " ", "\n".join(lines)),
                  f"tab_{name}_tr")
    text = header.strip() + "\n\\midrule\n" + "\n".join(lines) + "\n" + tail.strip() + "\n"
    (OUT / f"tab_{name}_tr.tex").write_text(text)
    return text


MAIN_LABELS = {
    "No control": "Kontrolsüz",
    r"LQR, $\rho = 3$": r"LQR, $\rho = 3$",
    "DQN (run 2, seed 0)": "DQN (2.\\ koşu)",
    "PPO, linear map ($p=1$)": "PPO, doğrusal ($p=1$)",
    "PPO, cubic map ($p=3$)": "PPO, kübik ($p=3$)",
}


def tab_main():
    def tf(cs):
        lab = MAIN_LABELS[cs[0]]
        mean_only = cs[2].split(" / ")[0]               # RMS sütunu metinde değil
        return [lab, cs[1], mean_only, cs[3], cs[4], cs[5]]
    table("main", "301200d5d150", r"""
\begin{tabular}{lccccc}
\toprule
& \multicolumn{2}{c}{Tutma} & \multicolumn{2}{c}{Toparlanma} & \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Kontrolcü & $\dv$ [m/s] & mesafe [km] & $\dv$ [m/s] & mesafe [km] & Tutulan \\
""", tf)


def tab_mismatch():
    table("mismatch", "b42b7f662d7e", r"""
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{4}{c}{$\dv$ [m/s] (ortalama mesafe [km])} & \multicolumn{2}{c}{$\times$ en iyi klasik} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-7}
$k$ & LQR & Bias-LQR & PPO & DR-PPO & PPO & DR-PPO \\
""")


def tab_phase8():
    table("phase8", "6552bb8e2158", r"""
\begin{tabular}{lcccc}
\toprule
 & \multicolumn{3}{c}{$\dv$ / aynı doğruluktaki en ucuz klasik} & RES-PPO \\
\cmidrule(lr){2-4}
$k$ & DR-PPO & MEM-PPO & RES-PPO & domine değil \\
""")


def tab_lstm_check():
    table("lstm_check", "d29f2f0aa95b", r"""
\begin{tabular}{llcccccc}
\toprule
 & & $\dv$ & mesafe & $\times$ & \%95 GA & \multicolumn{2}{c}{domine eden var mı?} \\
\cmidrule(lr){7-8}
$k$ & tohum & [m/s] & [km] & zarf & (bootstrap) & vars.\ filtre & ayarlı filtre \\
""")


MOON_LABELS = {"DR-PPO-M$^{\\dagger}$", "RES-PPO-M$^{\\dagger}$", "DR-PPO", "MEM-PPO",
               "RES-PPO", "LSTM-PPO"}


def tab_moon():
    """Sütun grupları (Ay / k=1+Ay) satır gruplarına çevrilir: 12 punto için dar."""
    head, body, tail = split_table((GEN / "tab_moon.tex").read_text())
    if _hash(head) != "d31ef574447d":
        raise ValueError(f"tab_moon.tex başlığı değişti ({_hash(head)})")
    rows = [[tr_cell(c) for c in cells(ln)] for ln in body]
    assert {r[0] for r in rows} == MOON_LABELS, {r[0] for r in rows}
    lines = [r"\multicolumn{4}{l}{\emph{Yalnız Ay}} \\"]
    lines += [row([r[0], r[1], r[2], r[3]]) for r in rows]
    lines += [r"\addlinespace", r"\multicolumn{4}{l}{\emph{$k = 1$ + Ay}} \\"]
    lines += [row([r[0], r[4], r[5], r[6]]) for r in rows]
    text = (r"""\begin{tabular}{lccc}
\toprule
 & $\times$ en iyi klasik & $\times$ en iyi klasik & domine \\
Ajan & (Ay-bilmez aileler) & (dört aile) & değil \\
\midrule
""" + "\n".join(lines) + "\n" + tail.strip() + "\n")
    check_turkish(re.sub(r"\\multicolumn\{\d+\}\{[^}]*\}", " ", "\n".join(lines)),
                  "tab_moon_tr")
    (OUT / "tab_moon_tr.tex").write_text(text)


def tab_k3():
    table("k3", "a297d9569fc8", r"""
\begin{tabular}{rrrccccc}
\toprule
 & & & \multicolumn{2}{c}{$\times$ zarf} & & $P$(domine & domine \\
\cmidrule(lr){4-5}
tohum & km & $\dv$ & önce & sonra & \%95 GA & değil) & değil \\
""", lambda cs: cs[:8])


MISSION_ROWS = [
    (r"^(SOHO|WIND|ACE), mid (\d{4})--(\d\d)$", r"\1, \2 ortası--\3"),
    (r"^JWST \(L2\), budget$", r"JWST (L2), bütçe"),
    (r"^classical, cheapest \+ Moon$", r"klasik, en ucuz + Ay"),
    (r"^classical, \$\\le\$10~km \+ Moon$", r"klasik, $\\le$10~km + Ay"),
    (r"^classical, cheapest$", r"klasik, en ucuz"),
    (r"^classical, \$\\le\$10~km$", r"klasik, $\\le$10~km"),
]
MISSION_ORBIT = [
    (r"^hold \$L_1\$, mean (.*)$", r"$L_1$ tutma, ort.\\ \1"),
    (r"^large Lissajous$", "geniş Lissajous"),
    (r"^halo about L2$", "L2 çevresinde halo"),
]


def tab_missions():
    def tf(cs):
        for pat, rep in MISSION_ROWS:
            cs[0] = re.sub(pat, rep, cs[0])
        cs[1] = "bu çalışma" if cs[1] == "this work" else re.sub(
            r"\\cite\{([^}]*)\}", r"\\textcite{\1}", cs[1])
        for pat, rep in MISSION_ORBIT:
            cs[3] = re.sub(pat, rep, cs[3])
        return cs
    table("missions", "72a4a835690b", r"""
\begin{tabular}{llll}
\toprule
Görev & Kaynak & $\dv$/yıl [m/s] & Yörünge / görev \\
""", tf)


def tab_ratio():
    table("ratio", "8f0d156953c7", r"""
\begin{tabular}{llccc}
\toprule
İtki eşlemesi & Eğitim tohumu & Tutma & Toparlanma & En iyi kontrol noktası \\
""")


def tab_robust():
    table("robust", "c4d10234ebe7", r"""
\begin{tabular}{lccc}
\toprule
Tarama & LQR & PPO kübik (tohum 0 / 1 / 2) & DQN \\
""")


def tab_lstm():
    table("lstm", "5eaf98db4269", r"""
\begin{tabular}{lccccc}
\toprule
 & \multicolumn{3}{c}{$\dv$ / aynı doğruluktaki en ucuz klasik} & LSTM & LSTM \\
\cmidrule(lr){2-4}
$k$ & DR-PPO & MEM-PPO & LSTM-PPO & / DR-PPO & domine değil \\
""")


def tab_lagrange():
    table("lagrange", "4eeddc73fe4d", r"""
\begin{tabular}{llll}
\toprule
Nokta & Dünya'ya uzaklık & Kararsız özdeğer $\lambda$ & $e$-katlanma süresi \\
""")


# ---------------------------------------------------------------- şekiller
def _load(name):
    with open(EXP / name) as fh:
        return list(csv.DictReader(fh))


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    serif = "Times New Roman" if "Times New Roman" in names else "Liberation Serif"
    # 12 punto: şekiller \linewidth (16 cm = 6.3 in) genişliğinde, ölçeklenmeden basılır
    plt.rcParams.update({
        "font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12, "legend.fontsize": 12,
        "xtick.labelsize": 12, "ytick.labelsize": 12, "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": 0.6, "lines.linewidth": 1.4,
        "pdf.fonttype": 42, "font.family": "serif", "font.serif": [serif],
        "mathtext.fontset": "stix", "axes.formatter.use_locale": False,
        "svg.hashsalt": "rapor", "pdf.compression": 6,
    })
    return plt


def _comma(v, _=None):
    s = f"{v:g}"
    return s.replace(".", ",")


def _log_axes(ax, axis="both"):
    import numpy as np
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    for a in {"x": [ax.xaxis], "y": [ax.yaxis], "both": [ax.xaxis, ax.yaxis]}[axis]:
        lo, hi = ax.get_xlim() if a is ax.xaxis else ax.get_ylim()
        span = np.log10(hi / lo) if lo > 0 and hi > lo else 1.0
        subs = (1.0, 2.0, 5.0) if span <= 1.2 else (1.0, 3.0) if span <= 2.2 else (1.0,)
        a.set_major_locator(LogLocator(base=10, subs=subs))
        a.set_major_formatter(FuncFormatter(_comma))
        a.set_minor_formatter(NullFormatter())


def _save(fig, name):
    fig.savefig(FIG / name, metadata={"CreationDate": None, "ModDate": None,
                                      "Producer": None, "Creator": None})


C = {"LQR": "#2471a3", "LQI": "#1e8449", "Bias-LQR": "#5d6d7e", "cubic": "#d68910",
     "linear": "#7d3c98", "PPO": "#d68910", "DR-PPO": "#c0392b", "MEM-PPO": "#8e44ad",
     "RES-PPO": "#16a085", "LSTM-PPO": "#1f618d", "RES-PPO-M": "#1abc9c"}
MARK = ("o", "s", "^")


def fig_seed_study():
    import numpy as np
    from matplotlib.lines import Line2D
    plt = _style()
    lqr = _load("seed_study_lqr.csv")
    per = [r for r in _load("seed_study.csv") if r["model"]]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.9))
    titles = {"holding": "(a) Tutma", "acquisition": "(b) Toparlanma (1000 km)"}
    for ax, scen in zip(axes, ("holding", "acquisition")):
        pts = [r for r in lqr if r["scenario"] == scen]
        x = np.array([float(r["mean_dist_km"]) for r in pts])
        y = np.array([float(r["dv_mps"]) for r in pts])
        left = np.array([r["left_branch"] == "True" for r in pts])
        k = int(np.flatnonzero(left).max())
        ax.plot(x[:k + 1], y[:k + 1], "-", color=C["LQR"], zorder=1)
        ax.plot(x[k:], y[k:], ":", color=C["LQR"], lw=1.1, zorder=1)
        for r in per:
            if r["scenario"] == scen:
                ax.plot(float(r["mean_dist_km"]), float(r["dv_mps"]),
                        MARK[int(r["train_seed"])], color=C[r["config"]], ms=7,
                        mec="white", mew=0.8, zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        if scen == "holding":
            ax.set_xlim(0.33, 2.6)
        _log_axes(ax)
        ax.set_xlabel("ort. mesafe [km]")
        ax.set_title(titles[scen], loc="left")
        ax.grid(True, which="major", color="#e6e6e6", lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(r"$\Delta v$ / yıl [m/s]")
    handles = [Line2D([], [], color=C["LQR"], label="LQR"),
               Line2D([], [], ls="", marker="o", color=C["cubic"], label="PPO kübik"),
               Line2D([], [], ls="", marker="o", color=C["linear"], label="PPO doğrusal")]
    handles += [Line2D([], [], ls="", marker=m, color="#555555", mfc="none",
                       label=f"tohum {i}") for i, m in enumerate(MARK)]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.01), handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.17, 1, 1), w_pad=1.0)
    _save(fig, "tohum_calismasi.pdf")
    plt.close(fig)


def _envelope(cls, k, scen, fam):
    pts = sorted((float(c["mean_dist_km"]), float(c["dv_mps"])) for c in cls
                 if float(c["k"]) == k and c["scenario"] == scen and c["family"] == fam
                 and float(c["survival"]) == 1.0)
    env, best = [], float("inf")
    for d, v in pts:
        if v < best:
            env.append((d, v))
            best = v
    return env


def fig_frontier_k1():
    """k = 1 (gerçek eksantriklik + SRP): klasik zarflar ve tüm PÖ aileleri."""
    plt = _style()
    cls = _load("model_mismatch_classical.csv")
    agents = ([r for r in _load("model_mismatch.csv") if r["family"] in ("PPO", "DR-PPO")]
              + [r for r in _load("phase8.csv") if r["family"] in ("MEM-PPO", "RES-PPO",
                                                                    "RES base")]
              + [r for r in _load("phase9.csv") if r["family"] == "LSTM-PPO"])
    agents = [r for r in agents if float(r["k"]) == 1.0
              and r["train_seed"] not in ("mean", "std")]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 4.4))
    for ax, scen, title in zip(axes, ("holding", "acquisition"),
                               ("(a) Tutma, $k = 1$", "(b) Toparlanma, $k = 1$")):
        for fam in ("LQR", "LQI", "Bias-LQR"):
            ax.plot(*zip(*_envelope(cls, 1.0, scen, fam)), "-", color=C[fam], lw=1.3,
                    label=fam)
        for fam, mk, lab in (("PPO", "o", "PPO"), ("DR-PPO", "^", "DR-PPO"),
                             ("MEM-PPO", "s", "MEM-PPO"), ("RES-PPO", "o", "RES-PPO"),
                             ("LSTM-PPO", "D", "LSTM-PPO"), ("RES base", "x", "RES tabanı")):
            sel = [r for r in agents if r["family"] == fam and r["scenario"] == scen]
            ax.plot([float(r["mean_dist_km"]) for r in sel], [float(r["dv_mps"]) for r in sel],
                    mk, color="black" if fam == "RES base" else C[fam],
                    ms=6 if fam == "RES base" else 4.5, mew=1.3 if fam == "RES base" else 0.4,
                    mec=None if fam == "RES base" else "white", label=lab, zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        _log_axes(ax)
        ax.set_title(title, loc="left")
        ax.set_xlabel("ort. mesafe [km]")
        ax.grid(True, which="major", color="#e6e6e6", lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(r"$\Delta v$ / yıl [m/s]")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01),
               handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.2, 1, 1), w_pad=1.0)
    _save(fig, "cephe_k1.pdf")
    plt.close(fig)


def fig_res_checkpoints():
    plt = _style()
    rows = _load("residual_checkpoints.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.3))
    for ax, (fam, title) in zip(axes, (("RES-PPO", "(a) RES-PPO"),
                                       ("RES-PPO-M", "(b) RES-PPO-M"))):
        sel = [r for r in rows if r["family"] == fam]
        for s in sorted({r["train_seed"] for r in sel}):
            pts = [(int(r["step"]) / 1e6, float(r["score"])) for r in sel if r["train_seed"] == s]
            ax.plot(*zip(*pts), "-", lw=0.9, color=C[fam], alpha=0.85,
                    label="kontrol noktaları" if s == "0" else None)
            ax.plot(*pts[0], "o", ms=4, color="black", label="seçilen" if s == "0" else None)
        ax.axhline(float(sel[0]["base_score"]), color="#17202a", ls="--", lw=1.0,
                   label="yalnız taban")
        ax.set_title(title, loc="left")
        ax.set_xlabel("eğitim adımı [milyon]")
        ax.xaxis.set_major_formatter(__import__("matplotlib").ticker.FuncFormatter(_comma))
        ax.yaxis.set_major_formatter(__import__("matplotlib").ticker.FuncFormatter(_comma))
        ax.grid(True, color="#e6e6e6", lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("seçim skoru")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.11, 1, 1), w_pad=1.0)
    _save(fig, "res_kontrol_noktalari.pdf")
    plt.close(fig)


def tab_phase10():
    """Faz 10: 12 punto için dar -- Δv ve mesafe sütunları ve son kontrol noktası
    satırları çıkarılır (metinde var)."""
    def tf(cs):
        task = (cs[0].replace("E--M", "Dünya--Ay"))
        if "^*" in cs[1]:                   # son kontrol noktaları metinde
            return None
        obs = cs[1].replace("raw", "ham")
        return [task, obs] + cs[4:8]
    table("phase10", "1f12b1865c3d", r"""
\begin{tabular}{llcccc}
\toprule
 & & \multicolumn{2}{c}{test tohumları} & \multicolumn{2}{c}{taze tohumlar} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Görev & Gözlem & tüm klasik & filtresiz/li & tüm klasik & filtresiz/li \\
""", transform=tf)


def fig_phase10():
    """Faz 10: (a) Dünya--Ay L1 cephesi, (b) navigasyon hatası taraması."""
    import math
    import numpy as np
    plt = _style()
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.5))
    ax = axes[0]
    cl = [r for r in _load("phase10_classical_point-em-l1.csv") if r["scenario"] == "holding"
          and float(r["survival"]) == 1.0]
    cols = {"LQR": "#2471a3", "LQG": "#1e8449", "Floquet": "#af7ac5",
            "Floquet-EKF": "#7d3c98"}
    for fam, c in cols.items():
        pts = [r for r in cl if r["family"] == fam]
        ax.plot([float(r["mean_dist_km"]) for r in pts], [float(r["dv_mps"]) for r in pts],
                ".", ms=3, color=c, alpha=0.6, label=fam)
    ag = [r for r in _load("phase10.csv") if r["task"] == "point-em-l1"
          and r["scenario"] == "holding"]
    for fam, mk, col, lab in (("PPO EM-L1", "^", "#d35400", "PPO (ham)"),
                              ("PPO-EKF EM-L1", "*", "#c0392b", "PPO (EKF)")):
        a = [r for r in ag if r["family"] == fam]
        ax.plot([float(r["mean_dist_km"]) for r in a], [float(r["dv_mps"]) for r in a], mk,
                ms=7, color=col, mec="k", mew=0.3, label=lab, zorder=4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    _log_axes(ax)
    ax.set_title("(a) Dünya–Ay $L_1$, tutma", loc="left")
    ax.set_xlabel("ort. mesafe [km]")
    ax.set_ylabel(r"$\Delta v$ / yıl [m/s]")
    ax = axes[1]
    nn = _load("nav_noise.csv")
    for fam, col, mk in (("DR-PPO", "#c0392b", "o"), ("DRN-PPO", "#e67e22", "s"),
                         ("LSTM-PPO", "#1f618d", "D"), ("RES-PPO", "#16a085", "^")):
        fs, md = [], []
        for f in (0.1, 0.3, 1.0, 3.0, 10.0):
            v = [float(r["ratio_all"]) for r in nn if r["family"] == fam
                 and float(r["nav"]) == f and r["scenario"] == "holding"]
            v = [x for x in v if math.isfinite(x)]
            if v:
                fs.append(f)
                md.append(float(np.median(v)))
        ax.plot(fs, md, marker=mk, ms=4, color=col, label=fam)
    ax.axhline(1.0, color="k", lw=0.6, ls=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    _log_axes(ax)
    ax.set_title("(b) navigasyon hatası", loc="left")
    ax.set_xlabel("hata / varsayılan")
    ax.set_ylabel(r"$\Delta v$ / klasik zarf")
    for a in axes:
        a.grid(True, which="major", color="#e6e6e6", lw=0.5)
        a.set_axisbelow(True)
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = axes[1].get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.01), handletextpad=0.2, columnspacing=0.7,
               fontsize=10)
    fig.tight_layout(rect=(0, 0.17, 1, 1), w_pad=1.0)
    _save(fig, "faz10.pdf")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    n = numbers()
    for step in (tab_main, tab_mismatch, tab_phase8, tab_lstm_check, tab_moon, tab_k3,
                 tab_missions, tab_ratio, tab_robust, tab_lagrange, tab_phase10, fig_seed_study, fig_frontier_k1, fig_res_checkpoints,
                 fig_phase10):
        step()
    meta = {"numbers": n, "source": "paper/generated (scripts/11_paper_assets.py)"}
    (OUT / "README.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"{n} makro, 11 tablo ve 4 şekil yazıldı: {OUT.relative_to(ROOT)}/, "
          f"{FIG.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
