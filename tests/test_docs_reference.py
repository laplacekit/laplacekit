"""The API reference build: quartodoc with the parser options of `docs/quartodoc_build.py`."""

import importlib.util
from pathlib import Path

import pytest
import quartodoc
import quartodoc.parsers

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "docs" / "quartodoc_build.py"
SPEC = importlib.util.spec_from_file_location("quartodoc_build", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
BUILD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BUILD)


def returns_rows(name: str) -> list[str]:
    """Body rows of the Returns table on `name`'s reference page."""

    page = quartodoc.MdRenderer().render(
        quartodoc.blueprint(quartodoc.Auto(name=name), package="laplacekit", parser="google")
    )
    table = page.split("## Returns", 1)[1].split("\n\n## ", 1)[0]

    return [line for line in table.splitlines() if line.startswith("|")][2:]


@pytest.fixture
def configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(quartodoc.parsers, "DEFAULT_OPTIONS", {})
    BUILD.configure()


@pytest.mark.usefixtures("configured")
def test_wrapped_returns_is_one_row() -> None:
    """`laplace` wraps its `Returns:` text over three unindented lines."""

    rows = returns_rows("laplace")

    assert len(rows) == 1
    assert "post.log_marglik()" in rows[0]


def test_makefile_builds_through_the_script() -> None:
    makefile = (ROOT / "makefile").read_text()

    assert "docs/quartodoc_build.py build --config docs/_quarto.yml" in makefile


def page(name: str) -> str:
    return quartodoc.MdRenderer().render(
        quartodoc.blueprint(quartodoc.Auto(name=name), package="laplacekit", parser="google")
    )


@pytest.mark.usefixtures("configured")
@pytest.mark.parametrize(
    ("name", "signature"),
    [
        ("KFAC", "KFAC(fisher='exact', mc_samples=None, form='expand', input_positions='all')"),
        ("EKFAC", "EKFAC(fisher='exact', mc_samples=None, form='expand', input_positions='all')"),
        ("DiagGGN", "DiagGGN(fisher='exact', mc_samples=None, observed=False)"),
        ("MC", "MC(n_samples=100)"),
        ("LowRankGGN", "LowRankGGN(rank"),
        ("Minimize", "Minimize(objective"),
    ],
)
def test_pytree_signature_shows_fields_and_defaults(name: str, signature: str) -> None:
    """`@pytree` classes are dataclasses, so the page shows their `__init__` (issue #14)."""

    assert signature in page(name)


@pytest.mark.usefixtures("configured")
def test_defaulted_pytree_field_is_not_required() -> None:
    table = page("KFAC").split("## Parameters", 1)[1].split("\n## ", 1)[0]
    rows = [line for line in table.splitlines() if line.startswith("| fisher")]

    assert len(rows) == 1
    assert "*required*" not in rows[0]
    assert "`'exact'`" in rows[0]
