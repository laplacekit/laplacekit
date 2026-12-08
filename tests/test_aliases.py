"""`lk.<alias>` imports a plugin package on first use."""

import importlib
import subprocess
import sys
from importlib import metadata

import pytest
from packaging.requirements import Requirement

import laplacekit as lk

# alias -> (plugin package, the modules the plugin imports from its library)
PLUGINS = {
    "transformers": ("laplacekit_transformers", ("transformers", "transformers.utils")),
    "diffusers": ("laplacekit_diffusers", ("diffusers", "diffusers.utils")),
    "subnet": ("laplacekit_subnet", ()),  # built on laplacekit alone
    "heteroscedastic": ("laplacekit_heteroscedastic", ()),
    "reward": ("laplacekit_reward", ()),
    "gp": ("laplacekit_gp", ()),
    "marglik": ("laplacekit_marglik", ()),
}
ALIASES = pytest.mark.parametrize("alias", list(PLUGINS))
WITH_LIBRARY = pytest.mark.parametrize("alias", [a for a, (_, libs) in PLUGINS.items() if libs])


def _import_fails(monkeypatch, alias, missing):
    real = importlib.import_module

    def import_module(name, package=None):
        if name == PLUGINS[alias][0]:
            raise ModuleNotFoundError(f"No module named {missing!r}", name=missing)

        return real(name, package)

    monkeypatch.setattr(importlib, "import_module", import_module)


def test_import_laplacekit_does_not_import_the_plugins():
    """`import laplacekit` and `from laplacekit import *` import no plugin and no library."""

    absent = [lib for _, libraries in PLUGINS.values() for lib in libraries[:1]]
    absent += [package for package, _ in PLUGINS.values()]
    code = "import sys\nimport laplacekit as lk\nfrom laplacekit import *\n"
    code += "".join(f"assert {name!r} not in sys.modules, '{name} imported'\n" for name in absent)

    for alias, (package, _) in PLUGINS.items():
        code += (
            f"assert {alias!r} not in lk.__all__\n"
            f"import {package}\n"
            f"assert lk.{alias} is {package}\n"
            f"assert lk.{alias}.plugin is {package}.plugin\n"
        )

    # One interpreter for every alias: each start costs a second or more.
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert run.returncode == 0, run.stderr


@ALIASES
def test_alias_is_the_plugin(alias):
    assert getattr(lk, alias) is importlib.import_module(PLUGINS[alias][0])


@ALIASES
def test_alias_missing_names_pip_extra(monkeypatch, alias):
    _import_fails(monkeypatch, alias, PLUGINS[alias][0])

    with pytest.raises(ImportError) as e:
        getattr(lk, alias)

    assert str(e.value) == (
        f'lk.{alias} needs the laplacekit-{alias} package: pip install "laplacekit[{alias}]"'
    )
    assert e.value.__cause__ is None and e.value.__suppress_context__


@ALIASES
def test_alias_missing_package_seen_by_the_import_system(monkeypatch, alias):
    monkeypatch.setitem(sys.modules, PLUGINS[alias][0], None)  # an absent package

    with pytest.raises(ImportError, match=rf'pip install "laplacekit\[{alias}\]"'):
        getattr(lk, alias)


@ALIASES
def test_alias_broken_plugin_reraises(monkeypatch, alias):
    _import_fails(monkeypatch, alias, alias)

    with pytest.raises(ModuleNotFoundError) as e:
        getattr(lk, alias)

    assert e.value.name == alias


@WITH_LIBRARY
def test_alias_reports_a_broken_install_as_it_is(monkeypatch, alias):
    package, libraries = PLUGINS[alias]
    importlib.import_module(package)  # so that delitem has something to remove

    # The package and its modules, so that the import runs again and reaches the library.
    for name in [m for m in sys.modules if m == package or m.startswith(f"{package}.")]:
        monkeypatch.delitem(sys.modules, name)

    for lib in libraries:
        monkeypatch.setitem(sys.modules, lib, None)

    with pytest.raises(ModuleNotFoundError) as e:
        getattr(lk, alias)

    assert e.value.name is not None and e.value.name.startswith(alias)


def test_sl_hf_is_gone():
    with pytest.raises(AttributeError, match="'hf'"):
        lk.hf  # noqa: B018


def test_unknown_attribute_is_an_attribute_error():
    with pytest.raises(AttributeError, match="nope"):
        lk.nope  # noqa: B018


@ALIASES
def test_extra_installs_the_plugin(alias):
    meta = metadata.metadata("laplacekit")
    requires = [Requirement(r) for r in meta.get_all("Requires-Dist", [])]
    plugin = [r for r in requires if r.name == f"laplacekit-{alias}"]
    own = [r for r in plugin if r.marker is not None and r.marker.evaluate({"extra": alias})]

    assert alias in meta.get_all("Provides-Extra", [])
    assert len(own) == 1 and not own[0].specifier  # unpinned: `supports` is the guard
    assert all(r.marker is not None for r in plugin)
    assert not any(r.marker.evaluate({"extra": ""}) for r in plugin)
    assert any(r.marker.evaluate({"extra": "all"}) for r in plugin)


@ALIASES
def test_plugins_lists_the_first_party_plugin(alias):
    """`lk.plugins()` loads each first-party plugin and lists its public names."""

    package = importlib.import_module(PLUGINS[alias][0])
    (info,) = [p for p in lk.plugins() if p.name == f"laplacekit-{alias}"]
    public = [name for name in package.__all__ if name not in ("plugin", "health")]

    assert info.error is None and info.supported
    assert info.supports == package.plugin.supports
    assert [name for name, _ in info.provides] == public
