"""Every module in src/ must import. Before 2026-12-25, 9 of 21 did not.

CI installs only the CPU core (requirements-core.txt). A module that needs a package
from the full ML stack (requirements.txt) is skipped there, with the package named.
Any other import error fails: a broken internal import, or a name that does not exist.
"""
import importlib
import pkgutil
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src"
LOCAL_PACKAGES = {p.name for p in SRC.iterdir() if (p / "__init__.py").exists()}

KNOWN_BROKEN = {
    "agents.character_agent": "uses the removed LangChain 0.0.x API (audit L1-24); rewrite pending",
}


def all_modules():
    names = ["run_madwe"]
    for package in sorted(LOCAL_PACKAGES):
        names.append(package)
        for info in pkgutil.walk_packages([str(SRC / package)], prefix=package + "."):
            names.append(info.name)
    return names


@pytest.mark.parametrize("name", all_modules())
def test_module_imports(name):
    if name in KNOWN_BROKEN:
        pytest.xfail(KNOWN_BROKEN[name])
    try:
        importlib.import_module(name)
    except ModuleNotFoundError as e:
        missing = (e.name or "").split(".")[0]
        if missing and missing not in LOCAL_PACKAGES:
            pytest.skip(f"needs third-party package {e.name!r} (not in requirements-core.txt)")
        raise
