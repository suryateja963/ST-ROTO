"""ST-ROTO setup (T-103, REQ-210): package, install, upgrade, rollback, repair, uninstall on a small fake checkout in
temporary folders (base and home are always temporary: the real %USERPROFILE%\\.nuke is never touched)."""
import io
import json
import os
import shutil
import sys
import zipfile

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools", "installer"))
import st_roto_setup as setup        # noqa: E402


def fake_repo(root, version, extra=b""):
    for rel, data in (("src/st_roto/__init__.py", b"# core\n" + extra), ("nuke_plugin/init.py", b"# plugin\n"),
                      ("nuke_plugin/menu.py", b"# menu\n"), ("models/manifests/m.json", b"{}"),
                      ("models/onnx/sam2.1-hiera-tiny/video/x.onnx", b"onnx" * 10), ("LICENSE", b"Apache-2.0"),
                      ("NOTICE", b"notice"), ("docs/MANUAL.md", b"# manual\n"), ("docs/INSTALL.md", b"# install\n"),
                      (".tools/nuke-py311/onnxruntime_gpu-1.dist-info/METADATA", b"m"),
                      (".tools/nuke-py311/numpy-2.dist-info/METADATA", b"m"),
                      (".tools/nuke-py311/opencv_python_headless-5.dist-info/METADATA", b"m"),
                      (".tools/nuke-py311/OpenEXR-3.dist-info/METADATA", b"m"),
                      (".tools/nuke-py311-dml/onnxruntime_directml-1.dist-info/METADATA", b"m"),
                      ("src/st_roto/__pycache__/junk.pyc", b"junk")):
        p = os.path.join(root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "wb").write(data)
    open(os.path.join(root, "VERSION"), "w").write(version)
    tiny = os.path.join(root, "models", "onnx", "sam2.1-hiera-tiny", "video", "x.onnx")
    exp = {"files": {"video/x.onnx": {"bytes": os.path.getsize(tiny), "sha256": setup.sha256(tiny)}}}
    open(os.path.join(root, "models", "manifests", "sam2.1-hiera-tiny.exports.json"), "w").write(json.dumps(exp))
    return root


@pytest.fixture
def env(tmp_path):
    home = tmp_path / "home"; (home / ".nuke").mkdir(parents=True)
    (home / ".nuke" / "init.py").write_text("import nuke\nnuke.pluginAddPath('C:/other/tool')\n")   # artist's own
    return {"base": str(tmp_path / "base"), "home": str(home), "tmp": tmp_path}


def test_package_contents_and_models_choice(env):
    repo = fake_repo(str(env["tmp"] / "repo"), "1.0.0")
    r = setup.build_package(repo, str(env["tmp"] / "p.zip"), models="tiny")
    names = zipfile.ZipFile(r["zip"]).namelist()
    assert "PACKAGE_MANIFEST.json" in names and "st_roto_setup.py" in names
    assert "payload/models/onnx/sam2.1-hiera-tiny/video/x.onnx" in names
    assert not any("__pycache__" in n for n in names)
    r0 = setup.build_package(repo, str(env["tmp"] / "p0.zip"), models="none")
    assert not any("models/onnx" in n for n in zipfile.ZipFile(r0["zip"]).namelist())


@pytest.mark.parametrize("remove, says", [
    (".tools/nuke-py311", "nuke-py311 is missing"), (".tools/nuke-py311-dml", "onnxruntime_directml is missing"),
    (".tools/nuke-py311/numpy-2.dist-info", "numpy is missing"), ("docs/MANUAL.md", "MANUAL.md is missing"),
    ("NOTICE", "NOTICE is missing"), ("models/onnx/sam2.1-hiera-tiny/video/x.onnx", "sam2.1-hiera-tiny .* missing"),
    ("VERSION", "VERSION is missing")])
def test_an_incomplete_checkout_builds_no_package(env, remove, says):
    repo = fake_repo(str(env["tmp"] / "repo"), "1.0.0")
    p = os.path.join(repo, *remove.split("/"))
    shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    out = str(env["tmp"] / "p.zip")
    with pytest.raises(ValueError, match=says):
        setup.build_package(repo, out)
    assert not os.path.exists(out)


def test_an_incomplete_or_changed_model_builds_no_package(env):
    repo = fake_repo(str(env["tmp"] / "repo"), "1.0.0")
    name = big_model(repo)
    open(os.path.join(repo, "models", "onnx", name, "video", "vencoder.onnx"), "wb").write(b"half")
    with pytest.raises(ValueError, match="another checksum"):
        setup.build_model_package(repo, name, str(env["tmp"] / "m.zip"))
    assert not os.path.exists(str(env["tmp"] / "m.zip"))


def test_the_menu_offers_the_newest_package():
    names = ["ST-ROTO-0.10.0.zip", "ST-ROTO-0.2.0.zip", "ST-ROTO-0.9.1.zip"]
    assert sorted(names, key=setup._version_key)[-1] == "ST-ROTO-0.10.0.zip"


def test_install_registers_without_touching_other_lines(env):
    repo = fake_repo(str(env["tmp"] / "repo"), "1.0.0")
    pkg = setup.build_package(repo, str(env["tmp"] / "p.zip"))["zip"]
    r = setup.install(pkg, env["base"], env["home"])
    assert r["version"] == "1.0.0" and os.path.exists(os.path.join(r["path"], "nuke_plugin", "init.py"))
    text = io.open(os.path.join(env["home"], ".nuke", "init.py")).read()
    assert "C:/other/tool" in text and setup.BEGIN in text and text.count(setup.BEGIN) == 1
    assert setup.registered_plugin(env["home"]).endswith("1.0.0/nuke_plugin")
    assert setup.verify(env["base"])["bad"] == []


def test_upgrade_rollback_repair_uninstall(env):
    pkg1 = setup.build_package(fake_repo(str(env["tmp"] / "r1"), "1.0.0"), str(env["tmp"] / "1.zip"))["zip"]
    pkg2 = setup.build_package(fake_repo(str(env["tmp"] / "r2"), "1.1.0", b"# new\n"), str(env["tmp"] / "2.zip"))["zip"]
    setup.install(pkg1, env["base"], env["home"])
    setup.install(pkg2, env["base"], env["home"])                       # upgrade
    st = setup.status(env["base"], env["home"])
    assert st["active"] == "1.1.0" and st["previous"] == "1.0.0" and st["registered_in_nuke"].endswith("1.1.0/nuke_plugin")
    setup.rollback(env["base"], env["home"])
    assert setup.status(env["base"], env["home"])["active"] == "1.0.0"
    setup.rollback(env["base"], env["home"])                            # and forward again
    # damage a file -> verify finds it -> repair from the package fixes it
    victim = os.path.join(env["base"], "1.1.0", "src", "st_roto", "__init__.py")
    open(victim, "wb").write(b"broken")
    assert setup.verify(env["base"])["bad"] == [("src/st_roto/__init__.py", "changed")]
    with pytest.raises(ValueError, match="--source"):
        setup.repair(None, env["base"], env["home"])
    fix = setup.repair(pkg2, env["base"], env["home"])
    assert fix["fixed"] == ["src/st_roto/__init__.py"] and fix["still_bad"] == []
    open(victim, "wb").write(b"x")                                      # damaged again ...
    with pytest.raises(ValueError, match="version"):
        setup.repair(pkg1, env["base"], env["home"])                    # ... and the wrong package is refused
    setup.repair(pkg2, env["base"], env["home"])
    u = setup.uninstall(env["base"], env["home"])
    assert u["unregistered"] and not os.path.exists(env["base"])
    text = io.open(os.path.join(env["home"], ".nuke", "init.py")).read()
    assert text == "import nuke\nnuke.pluginAddPath('C:/other/tool')\n"   # the artist's file exactly as before


def test_damaged_package_installs_nothing(env):
    repo = fake_repo(str(env["tmp"] / "repo"), "1.0.0")
    pkg = setup.build_package(repo, str(env["tmp"] / "p.zip"))["zip"]
    bad = str(env["tmp"] / "bad.zip")
    with zipfile.ZipFile(pkg) as zin, zipfile.ZipFile(bad, "w") as zout:
        for n in zin.namelist():
            data = zin.read(n)
            zout.writestr(n, b"tampered" if n.endswith("menu.py") else data)
    with pytest.raises(ValueError, match="damaged"):
        setup.install(bad, env["base"], env["home"])
    assert not os.path.exists(os.path.join(env["base"], "1.0.0"))
    assert setup.registered_plugin(env["home"]) is None


def test_uninstall_removes_init_py_it_created(tmp_path):
    home = str(tmp_path / "h")
    pkg = setup.build_package(fake_repo(str(tmp_path / "r"), "2.0"), str(tmp_path / "p.zip"))["zip"]
    setup.install(pkg, str(tmp_path / "b"), home)
    assert os.path.exists(os.path.join(home, ".nuke", "init.py"))
    setup.uninstall(str(tmp_path / "b"), home)
    assert not os.path.exists(os.path.join(home, ".nuke", "init.py"))


# ------------------------------------------------------------------ the artist's init.py (audit fix 4)
ARTIST_FILES = {
    "windows-1252": u"# r\u00e9glages studio\nimport nuke\nstudio = 1\n".encode("cp1252"),
    "utf-8 bom + crlf": b"\xef\xbb\xbf" + u"# \u65e5\u672c\r\nimport nuke\r\n\r\n\r\n".encode("utf-8"),
    "mixed line ends": b"a = 1\r\nb = 2\nc = 3\r\n",
}


def init_file(home, data=None):
    p = os.path.join(home, ".nuke", "init.py")
    if data is not None:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "wb").write(data)
    return p


@pytest.fixture
def pkg(env):
    return setup.build_package(fake_repo(str(env["tmp"] / "repo"), "1.0.0"), str(env["tmp"] / "p.zip"))["zip"]


@pytest.mark.parametrize("kind", sorted(ARTIST_FILES))
def test_init_py_comes_back_byte_for_byte(env, pkg, kind):
    orig = ARTIST_FILES[kind]
    p = init_file(env["home"], orig)
    setup.install(pkg, env["base"], env["home"])
    setup.install(pkg, env["base"], env["home"])                 # again: the block is replaced, not repeated
    data = open(p, "rb").read()
    assert data.startswith(orig) and data.count(b">>> ST-ROTO >>>") == 1
    assert open(p + ".before-st-roto", "rb").read() == orig
    setup.uninstall(env["base"], env["home"])
    assert open(p, "rb").read() == orig and os.listdir(os.path.dirname(p)) == ["init.py"]


def test_lines_added_after_the_block_survive(env, pkg):
    p = init_file(env["home"], b"a = 1\n")
    setup.install(pkg, env["base"], env["home"])
    open(p, "ab").write(b"\n\nb = 2\n")
    setup.install(pkg, env["base"], env["home"])
    setup.uninstall(env["base"], env["home"])
    assert open(p, "rb").read() == b"a = 1\n\n\nb = 2\n"
    assert open(p + ".before-st-roto", "rb").read() == b"a = 1\n"   # differs from the file now: kept


@pytest.mark.parametrize("data, says", [
    (b"a = 1\n# >>> ST-ROTO >>>\nimport nuke\nb = 2\n", "damaged ST-ROTO block"),
    (b"a = 1\n# <<< ST-ROTO <<<\nb = 2\n", "damaged ST-ROTO block"),
    (u"import nuke\n".encode("utf-16"), "UTF-16")])
def test_an_init_py_that_cannot_be_changed_safely_stops_the_install(env, pkg, data, says):
    p = init_file(env["home"], data)
    with pytest.raises(ValueError, match=says):
        setup.install(pkg, env["base"], env["home"])
    assert open(p, "rb").read() == data and not os.path.exists(env["base"])
    assert setup.status(env["base"], env["home"])["registered_in_nuke"] is None      # status still works


def test_a_failed_write_leaves_the_old_init_py(env, monkeypatch):
    p = init_file(env["home"], b"import studio\n" * 50)

    def full(*a):
        raise OSError("disk full")
    monkeypatch.setattr(setup.os, "replace", full)
    with pytest.raises(OSError):
        setup.register(env["home"], "C:/x/nuke_plugin")
    assert open(p, "rb").read() == b"import studio\n" * 50
    assert not os.path.exists(p + ".st-roto-part")


def test_the_block_runs_whatever_the_folder_name_and_file_encoding(env):
    p = init_file(env["home"], b"# -*- coding: cp1252 -*-\n# \xe9\n")
    folder = u"C:/Users/Jos\u00e9 O'Neil/\u65e5\u672c/nuke_plugin"
    setup.register(env["home"], folder)
    assert setup.registered_plugin(env["home"]) == folder
    seen = []
    fake = type(sys)("nuke"); fake.pluginAddPath = seen.append
    old = sys.modules.get("nuke"); sys.modules["nuke"] = fake
    try:
        exec(compile(open(p, "rb").read(), p, "exec"), {})
    finally:
        sys.modules.pop("nuke") if old is None else sys.modules.update(nuke=old)
    assert seen == [folder]


# ------------------------------------------------------------------ model packages (release 0.1.0, D-046)
def big_model(repo, name="sam2.1-hiera-large", data=b"large" * 20):
    """A separately shipped model in the fake checkout + the export manifest the version expects for it."""
    rel = "video/vencoder.onnx"
    p = os.path.join(repo, "models", "onnx", name, *rel.split("/"))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "wb").write(data)
    exp = {"files": {rel: {"bytes": len(data), "sha256": setup.sha256(p)}}}
    open(os.path.join(repo, "models", "manifests", name + ".exports.json"), "w").write(json.dumps(exp))
    return name


def test_model_package_installs_next_to_the_main_package(env):
    repo = fake_repo(str(env["tmp"] / "repo"), "0.1.0")
    name = big_model(repo)
    rel = env["tmp"] / "release"; rel.mkdir()
    pkg = setup.build_package(repo, str(rel / "ST-ROTO-0.1.0.zip"))["zip"]
    m = setup.build_model_package(repo, name, str(rel / ("ST-ROTO-model-%s.zip" % name)))
    zn = zipfile.ZipFile(m["zip"]).namelist()
    assert setup.MODEL_MANIFEST in zn and "payload/models/onnx/%s/video/vencoder.onnx" % name in zn
    assert not any("sam2.1-hiera-large" in n for n in zipfile.ZipFile(pkg).namelist() if "onnx/" in n)
    assert setup.model_packages_near(pkg) == [m["zip"]]
    r = setup.install_with_models(pkg, setup.model_packages_near(pkg), env["base"], env["home"])
    assert r["models"][0]["model"] == name
    st = setup.status(env["base"], env["home"])
    assert st["models"] == [name, "sam2.1-hiera-tiny"]
    assert setup.verify(env["base"])["bad"] == []                      # the model is covered by verify / repair
    # damaged model file -> repair re-installs it from the model package next to the main package
    victim = os.path.join(env["base"], "0.1.0", "models", "onnx", name, "video", "vencoder.onnx")
    open(victim, "wb").write(b"broken")
    assert setup.verify(env["base"])["bad"] == [("models/onnx/%s/video/vencoder.onnx" % name, "changed")]
    fix = setup.repair(pkg, env["base"], env["home"])
    assert fix["still_bad"] == [] and any(name in f for f in fix["fixed"])


def test_model_package_checked_against_the_version(env):
    repo = fake_repo(str(env["tmp"] / "repo"), "0.1.0")
    pkg = setup.build_package(repo, str(env["tmp"] / "p.zip"))["zip"]
    other = fake_repo(str(env["tmp"] / "other"), "0.1.0")
    name = big_model(other, data=b"another export")              # same name, different files than 0.1.0 expects
    m = setup.build_model_package(other, name, str(env["tmp"] / "m.zip"))["zip"]
    with pytest.raises(ValueError, match="install ST-ROTO itself first"):
        setup.install_model(m, env["base"])
    setup.install(pkg, env["base"], env["home"])
    with pytest.raises(ValueError, match="does not know the model"):       # 0.1.0 has no manifest for it
        setup.install_model(m, env["base"])
    big_model(repo, data=b"the real export")                              # now it does, with other checksums
    pkg = setup.build_package(repo, str(env["tmp"] / "p2.zip"))["zip"]
    setup.install(pkg, env["base"], env["home"])
    with pytest.raises(ValueError, match="does not match"):
        setup.install_model(m, env["base"])
    assert not os.path.exists(os.path.join(env["base"], "0.1.0", "models", "onnx", name))


def test_damaged_model_package_installs_nothing(env):
    repo = fake_repo(str(env["tmp"] / "repo"), "0.1.0")
    name = big_model(repo)
    pkg = setup.build_package(repo, str(env["tmp"] / "p.zip"))["zip"]
    m = setup.build_model_package(repo, name, str(env["tmp"] / "m.zip"))["zip"]
    bad = str(env["tmp"] / "bad.zip")
    with zipfile.ZipFile(m) as zin, zipfile.ZipFile(bad, "w") as zout:
        for n in zin.namelist():
            zout.writestr(n, b"tampered!" if n.endswith(".onnx") else zin.read(n))
    setup.install(pkg, env["base"], env["home"])
    with pytest.raises(ValueError, match="damaged"):
        setup.install_model(bad, env["base"])
    assert not os.path.exists(os.path.join(env["base"], "0.1.0", "models", "onnx", name))
    assert [d for d in os.listdir(env["base"]) if d.startswith("st_roto_model_")] == []   # work folder removed


def test_upgrade_carries_separately_installed_models(env):
    r1 = fake_repo(str(env["tmp"] / "r1"), "0.1.0")
    name = big_model(r1)
    pkg1 = setup.build_package(r1, str(env["tmp"] / "1.zip"))["zip"]
    m = setup.build_model_package(r1, name, str(env["tmp"] / "m.zip"))["zip"]
    setup.install(pkg1, env["base"], env["home"])
    setup.install_model(m, env["base"])
    r2 = fake_repo(str(env["tmp"] / "r2"), "0.2.0", b"# new\n")
    big_model(r2)                                                # 0.2.0 expects the same export
    r = setup.install(setup.build_package(r2, str(env["tmp"] / "2.zip"))["zip"], env["base"], env["home"])
    assert r["models_carried_over"] == [name]
    assert setup.verify(env["base"])["bad"] == []
    r3 = fake_repo(str(env["tmp"] / "r3"), "0.3.0", b"# newer\n")
    big_model(r3, data=b"re-exported")                           # 0.3.0 expects a new export: not carried
    r = setup.install(setup.build_package(r3, str(env["tmp"] / "3.zip"))["zip"], env["base"], env["home"])
    assert r["models_carried_over"] == []
    assert name not in setup.status(env["base"], env["home"])["models"]


# ------------------------------------------------------------------ DEF-016: same version installed again
def test_reinstall_of_the_same_version_keeps_the_separate_model(env):
    repo = fake_repo(str(env["tmp"] / "repo"), "0.1.0")
    name = big_model(repo)
    pkg = setup.build_package(repo, str(env["tmp"] / "p.zip"))["zip"]          # no model package next to it
    m = setup.build_model_package(repo, name, str(env["tmp"] / "large.zip"))["zip"]
    setup.install(pkg, env["base"], env["home"])
    setup.install_model(m, env["base"])
    r = setup.install(pkg, env["base"], env["home"])
    assert r["models_carried_over"] == [name] and r["models_not_carried_over"] == []
    assert setup.status(env["base"], env["home"])["models"] == [name, "sam2.1-hiera-tiny"]
    v = setup.verify(env["base"])                                             # still covered by verify / repair
    assert v["bad"] == [] and v["files"] == len(json.load(open(os.path.join(r["path"], setup.MANIFEST)))["files"])
    assert not [d for d in os.listdir(env["base"]) if d.endswith(".installing")]


def test_reinstall_reports_a_damaged_model_it_leaves_behind(env):
    repo = fake_repo(str(env["tmp"] / "repo"), "0.1.0")
    name = big_model(repo)
    pkg = setup.build_package(repo, str(env["tmp"] / "p.zip"))["zip"]
    setup.install(pkg, env["base"], env["home"])
    setup.install_model(setup.build_model_package(repo, name, str(env["tmp"] / "large.zip"))["zip"], env["base"])
    open(os.path.join(env["base"], "0.1.0", "models", "onnx", name, "video", "vencoder.onnx"), "wb").write(b"broken")
    r = setup.install(pkg, env["base"], env["home"])
    assert r["models_carried_over"] == [] and r["models_not_carried_over"] == [name]
    assert setup.verify(env["base"])["bad"] == []


def test_reinstall_that_fails_while_copying_the_model_keeps_the_old_install(env, monkeypatch):
    repo = fake_repo(str(env["tmp"] / "repo"), "0.1.0")
    name = big_model(repo)
    pkg = setup.build_package(repo, str(env["tmp"] / "p.zip"))["zip"]
    setup.install(pkg, env["base"], env["home"])
    setup.install_model(setup.build_model_package(repo, name, str(env["tmp"] / "large.zip"))["zip"], env["base"])

    def full(*a, **k):
        raise OSError("no space left")
    monkeypatch.setattr(setup.shutil, "copytree", full)
    with pytest.raises(OSError):
        setup.install(pkg, env["base"], env["home"])
    assert setup.status(env["base"], env["home"])["models"] == [name, "sam2.1-hiera-tiny"]
    assert setup.verify(env["base"])["bad"] == []
