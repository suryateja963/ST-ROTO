"""T-125: docs/API_REFERENCE.md is generated from the source and must stay in step with it."""
import os
import subprocess
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


@pytest.mark.skipif(sys.version_info < (3, 9), reason="the generator uses ast.unparse (Python 3.9+)")
def test_api_reference_is_up_to_date():
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "docs", "build_api_reference.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_manual_and_guides_exist_and_link_each_other():
    docs = {n: open(os.path.join(ROOT, "docs", n), encoding="utf-8").read()
            for n in ("MANUAL.md", "DEVELOPER_GUIDE.md", "INSTALL.md", "API_REFERENCE.md")}
    assert "docs/INSTALL.md" in docs["MANUAL.md"] and "docs/API_REFERENCE.md" in docs["DEVELOPER_GUIDE.md"]


# ------------------------------------------------------------------ one version number, no contradicting documents
def text(*rel):
    with open(os.path.join(ROOT, *rel), encoding="utf-8") as fh:
        return fh.read()


def test_the_version_is_written_in_one_place():
    import st_roto
    version = text("VERSION").strip()
    assert st_roto.__version__ == version
    pyproject = text("pyproject.toml")
    assert 'dynamic = ["version"]' in pyproject and "\nversion = \"" not in pyproject
    assert "For ST-ROTO %s.x" % version.rsplit(".", 1)[0] in text("docs", "MANUAL.md")
    assert "ST-ROTO %s" % version in text("docs", "releases", version + ".md")


def test_documents_do_not_repeat_numbers_that_go_stale():
    row = [x for x in text("docs", "ACCEPTANCE.md").splitlines() if x.startswith("| 20 |")][0]
    assert "recorded" not in row                               # DEFECTS.md is the only place that counts defects
    readme = text("README.md")
    assert "ST-ROTO-<version>.zip" in readme and "ST-ROTO-0." not in readme


def test_every_defect_row_is_complete():
    rows = [x for x in text("DEFECTS.md").splitlines() if x.startswith("| DEF-")]
    ids = [x[2:9] for x in rows]
    assert ids == sorted(set(ids)) and all(x.count("|") >= 9 for x in rows)
