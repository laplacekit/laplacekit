"""Run the quartodoc CLI with this repo's parser options.

A `Returns:` or `Yields:` section here is one value whose text wraps over
several lines. Griffe's default reads each line as its own value, one table row
each, and quartodoc has no setting for it, so the options go into its defaults
table.

Griffe rebuilds `__init__` only for classes decorated with
`dataclasses.dataclass`. Our components use `@pytree`, which makes a frozen
dataclass, and mark fields with `static(...)`, `added_static(...)` or
`added_leaf(...)`. Without telling griffe, their pages show an empty signature
and every field as required.
"""

from typing import Any

import griffe._internal.extensions.dataclasses as griffe_dataclasses
import quartodoc.parsers
from quartodoc.__main__ import cli

GOOGLE = {"returns_multiple_items": False}

DATACLASS = {
    "dataclasses.dataclass",
    "laplacekit.core.pytree",
    "laplacekit.core._pytree.pytree",
}
FIELD = {
    "dataclasses.field",
    "laplacekit.core.static",
    "laplacekit.core._pytree.static",
    "laplacekit.core.added_static",
    "laplacekit.core._pytree.added_static",
    "laplacekit.core.added_leaf",
    "laplacekit.core._pytree.added_leaf",
}


def _dataclass_decorator(decorators: list[Any]) -> Any:
    for decorator in decorators:
        if getattr(decorator.value, "canonical_path", None) in DATACLASS:
            return decorator.value

    return None


def _field_arguments(attribute: Any) -> dict[str, Any]:
    value = attribute.value

    if isinstance(value, griffe_dataclasses.ExprAttribute):
        value = value.last

    call = isinstance(value, griffe_dataclasses.ExprCall)

    if call and value.canonical_path in FIELD:
        return griffe_dataclasses._expr_args(value)

    return {}


def configure() -> None:
    """Set quartodoc's Google parser options and teach griffe `@pytree`."""

    quartodoc.parsers.DEFAULT_OPTIONS["google"] = GOOGLE

    griffe_dataclasses._dataclass_decorator = _dataclass_decorator
    griffe_dataclasses._field_arguments = _field_arguments
    griffe_dataclasses._dataclass_parameters.cache_clear()


if __name__ == "__main__":
    configure()
    cli()
