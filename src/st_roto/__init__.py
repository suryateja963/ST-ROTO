"""ST-ROTO core: Nuke-independent, AI-independent rotoscoping engine (pre-release).

Layering (ARCHITECTURE.md, D-026): this package must never import nuke, Qt or onnxruntime, so that
traditional roto works with every AI feature disabled (master prompt section 3) and the core is
unit-testable outside Nuke. Code must remain Python 3.7 compatible (Nuke 13, D-017).
"""
import os as _os


def _read_version():
    """The number in VERSION at the root of the repository or of the installed copy (the only place it is written)."""
    root = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    try:
        with open(_os.path.join(root, "VERSION"), encoding="utf-8") as fh:
            return fh.read().strip()
    except OSError:
        return "unknown"


__version__ = _read_version()
