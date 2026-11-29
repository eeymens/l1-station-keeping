"""The locked environment must be able to load every committed model (audit Ö9)."""

import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _name(req):
    return re.split(r"[<>=!~\[; ]", req.strip(), maxsplit=1)[0].lower().replace("_", "-")


def test_lock_file_pins_every_declared_dependency():
    """requirements-lock.txt lacked sb3-contrib, so the LSTM models could not be
    loaded from a locked install. Every dependency and extra must be pinned."""
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    declared = {_name(r) for r in meta["dependencies"]}
    for extra in meta["optional-dependencies"].values():
        declared |= {_name(r) for r in extra}
    pinned = {}
    for line in (ROOT / "requirements-lock.txt").read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            name, _, version = line.partition("==")
            pinned[_name(name)] = version
    missing = sorted(declared - set(pinned))
    assert not missing, f"not pinned in requirements-lock.txt: {missing}"
    assert all(pinned[n] for n in declared), "every pin needs an exact version"


def test_committed_lstm_models_load():
    """The five LSTM-PPO models need sb3-contrib (RecurrentPPO)."""
    pytest.importorskip("sb3_contrib", reason="the 'rl' extra (sb3-contrib) is not installed")
    from cr3bp.training import load_policy
    for s in range(5):
        if not (ROOT / "models" / f"ppo_lstm_s{s}.zip").exists():
            pytest.skip("models/ppo_lstm_s*.zip not present")
        _, policy = load_policy(ROOT / "models", f"ppo_lstm_s{s}")[:2]
        assert callable(policy)


def test_paper_figures_exist_and_are_listed_for_overleaf():
    """Audit (small): the Overleaf figure list in paper/README.md was out of date."""
    tex = (ROOT / "paper" / "main.tex").read_text()
    readme = (ROOT / "paper" / "README.md").read_text()
    figs = re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", tex)
    assert figs
    for f in figs:
        found = [p for p in (ROOT / "figures").glob(f + ".*")]
        assert found, f"figure {f} is not in figures/"
        assert any(p.name in readme for p in found), f"{f} missing from paper/README.md"


def test_every_reference_is_cited_and_every_citation_defined():
    """Audit (small): sutton2018 sat in references.bib without a citation."""
    bib = (ROOT / "paper" / "references.bib").read_text()
    tex = (ROOT / "paper" / "main.tex").read_text()
    for name in ("generated",):                 # citations inside generated tables count too
        for f in (ROOT / "paper" / name).glob("*.tex"):
            tex += f.read_text()
    keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
    cited = {k.strip() for c in re.findall(r"\\cite[tp]?\{([^}]+)\}", tex) for k in c.split(",")}
    assert not keys - cited, f"in references.bib but never cited: {sorted(keys - cited)}"
    assert not cited - keys, f"cited but not in references.bib: {sorted(cited - keys)}"
