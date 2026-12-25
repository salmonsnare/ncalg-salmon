"""Check that every public name is covered by an API page."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = Path(__file__).resolve().parent / "api"


def documented_modules() -> set[str]:
    """Return module names that have an automodule API page."""
    modules = set()
    for path in API.glob("*.rst"):
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith(".. automodule::"):
                modules.add(stripped.split("::", 1)[1].strip())
    return modules


def missing_names(exports=None) -> list[str]:
    """Return exported names that are not covered by an API page.

    Parameters
    ----------
    exports : sequence of str, optional
        Names to check. Default is ``ncalg.__all__``.

    Returns
    -------
    list of str
    """
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import ncalg

    names = list(ncalg.__all__ if exports is None else exports)
    modules = documented_modules()
    covered = set()
    for module_name in modules:
        module = importlib.import_module(module_name)
        covered.update(dir(module))
    # The package root re-exports names; a name is covered when its defining
    # module has an API page.
    missing = []
    for name in names:
        if name in {"__version__"}:
            continue
        if name not in covered:
            missing.append(name)
    return missing


def main() -> int:
    missing = missing_names()
    if missing:
        print("missing API names: " + ", ".join(missing), file=sys.stderr)
        return 1
    print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
