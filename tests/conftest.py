"""Make missing RL packages visible instead of silently skipping their tests (audit).

The RL tests use pytest.importorskip, so without the ``rl`` extra they are
skipped. That is convenient for a quick physics-only check, but it must never
go unnoticed:

* the session header says whether the RL extra is installed;
* the end of the run prints a red line with the number of skipped RL tests;
* with ``L1_REQUIRE_RL=1`` (set by ``make test`` and in CI) a missing package
  is an error, so a broken install cannot pass as a green run.
"""

import importlib.util
import os

import pytest

RL_PACKAGES = ("gymnasium", "stable_baselines3", "sb3_contrib")


def _missing():
    return [m for m in RL_PACKAGES if importlib.util.find_spec(m) is None]


def pytest_report_header(config):
    m = _missing()
    if not m:
        return "RL extra: installed (gymnasium, stable-baselines3, sb3-contrib)"
    return (f"RL extra: MISSING {', '.join(m)} -> the RL tests will be SKIPPED "
            "(pip install -e '.[rl]'; L1_REQUIRE_RL=1 turns this into an error)")


def pytest_configure(config):
    if os.environ.get("L1_REQUIRE_RL") == "1" and _missing():
        raise pytest.UsageError(
            f"L1_REQUIRE_RL=1 but {', '.join(_missing())} not installed: "
            "pip install -e '.[rl]' (or -r requirements-lock.txt)")


def pytest_terminal_summary(terminalreporter):
    m = _missing()
    skipped = terminalreporter.stats.get("skipped", [])
    if m and skipped:
        terminalreporter.write_sep(
            "!", f"{len(skipped)} skips (a skipped module counts once) because "
                 f"{', '.join(m)} is not installed: the RL code is NOT tested",
            red=True, bold=True)
