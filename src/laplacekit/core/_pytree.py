"""The one place that touches torch's (private) pytree registry.

`@pytree` turns a class into a frozen dataclass whose fields are pytree children,
except fields marked `static()`, which go into the treedef context. That makes
`torch.func.grad` and `vmap` see the tensors inside `@pytree` objects.
"""

import dataclasses
from collections.abc import Callable, Mapping
from typing import Any, Protocol, cast, dataclass_transform, overload, runtime_checkable

import torch
import torch.utils._pytree as _pt
from typing_extensions import TypeVar

T = TypeVar("T", infer_variance=True)
C = TypeVar("C", bound="type", infer_variance=True)


_STATIC = "laplacekit_static"
_LOADS_DEFAULT = "laplacekit_loads_default"

PYTREE_CLASSES: dict[str, type] = {}
"""Every `@pytree` class, by `"module:qualname"`: the classes `lk.load` may rebuild."""


@overload
def static(*, default: T, kw_only: bool = False) -> T: ...


@overload
def static(*, default_factory: Callable[[], T], kw_only: bool = False) -> T: ...


@overload
def static(*, kw_only: bool = False) -> Any: ...


def static(**kwargs: Any) -> Any:
    """Mark a field as static: part of the structure, not a pytree leaf.

    Args:
        **kwargs: Passed to `dataclasses.field`: `default` or `default_factory`, and
            `kw_only=True` for a field that only a keyword sets.

    Returns:
        A dataclass field.
    """

    return dataclasses.field(metadata={_STATIC: True}, **kwargs)


@overload
def added_static(*, default: T) -> T: ...


@overload
def added_static(*, default_factory: Callable[[], T]) -> T: ...


def added_static(**kwargs: Any) -> Any:
    """Mark a static field that a class gains after files with it were saved.

    Use it in place of `static()` for a new field of a `@pytree` class that `lk.save`
    writes. A file saved before the field existed lacks it, and `lk.load` gives the field
    its default, so the default must keep the behaviour from before the field existed.
    Any other field missing from a file makes `lk.load` raise `StructureError`.

    ```python
    @lk.core.pytree
    class MyMethod:
        fisher: str = lk.core.static(default="exact")
        # Added later. "all" is what the class did before, so old files load unchanged.
        positions: str = lk.core.added_static(default="all")
    ```

    Args:
        **kwargs: `default` or `default_factory`, passed to `dataclasses.field`.

    Returns:
        A dataclass field.
    """

    return dataclasses.field(metadata={_STATIC: True, _LOADS_DEFAULT: True}, **kwargs)


@overload
def added_leaf(*, default: T) -> T: ...


@overload
def added_leaf(*, default_factory: Callable[[], T]) -> T: ...


def added_leaf(**kwargs: Any) -> Any:
    """Mark a leaf field that a class gains after files with it were saved.

    The counterpart of `added_static` for a field that is a pytree leaf, such as a tensor.
    A file saved before the field existed lacks it, and `lk.load` gives the field its
    default, so the default must keep the behaviour from before the field existed. `None`
    is a common choice: the class then reads `None` as "an old file" and falls back to
    what it did before.

    ```python
    @lk.core.pytree
    class MyStat:
        total: Tensor
        # Added later. None means a file from before, where kept equals total.
        kept: Tensor | None = lk.core.added_leaf(default=None)
    ```

    Args:
        **kwargs: `default` or `default_factory`, passed to `dataclasses.field`.

    Returns:
        A dataclass field.
    """

    return dataclasses.field(metadata={_LOADS_DEFAULT: True}, **kwargs)


def loads_default(f: dataclasses.Field[Any]) -> bool:
    """Whether `lk.load` fills `f` with its default when a file lacks it (an added field)."""

    return bool(f.metadata.get(_LOADS_DEFAULT, False))


@dataclass_transform(
    frozen_default=True, field_specifiers=(dataclasses.field, static, added_static, added_leaf)
)
def pytree(cls: C) -> C:
    """Make `cls` a frozen dataclass registered as a torch pytree node.

    Args:
        cls: The class to decorate. Its fields marked `static()` go into the treedef
            context; the others are children.

    Returns:
        The frozen dataclass, registered.
    """

    own_repr = "__repr__" in cls.__dict__
    dc: type[Any] = dataclasses.dataclass(frozen=True)(cls)
    fs = dataclasses.fields(dc)

    if not own_repr:
        dc.__repr__ = _compact_repr
    children = tuple(f.name for f in fs if not f.metadata.get(_STATIC, False))
    statics = tuple(f.name for f in fs if f.metadata.get(_STATIC, False))

    def flatten(obj: Any) -> tuple[list[Any], tuple[Any, ...]]:
        return [getattr(obj, n) for n in children], tuple(getattr(obj, n) for n in statics)

    def unflatten(values: Any, context: tuple[Any, ...]) -> Any:
        obj = object.__new__(dc)

        for n, v in zip(children, values, strict=True):
            object.__setattr__(obj, n, v)

        for n, v in zip(statics, context, strict=True):
            object.__setattr__(obj, n, v)

        return obj

    def flatten_with_keys(obj: Any) -> tuple[list[tuple[Any, Any]], tuple[Any, ...]]:
        vals, ctx = flatten(obj)
        return [(_pt.GetAttrKey(n), v) for n, v in zip(children, vals, strict=True)], ctx

    PYTREE_CLASSES[f"{dc.__module__}:{dc.__qualname__}"] = dc

    _pt.register_pytree_node(
        dc,
        flatten,
        unflatten,
        serialized_type_name=f"{dc.__module__}.{dc.__qualname__}",
        flatten_with_keys_fn=flatten_with_keys,
    )

    return cast(C, dc)


@runtime_checkable
class _HasReplace(Protocol):
    def __replace__(self, /, **changes: Any) -> Any: ...


def replace(obj: T, /, **changes: Any) -> T:
    """A copy of `obj` with some fields changed, as `copy.replace` in Python 3.13.

    An object with its own `__replace__` makes the copy itself. Before Python 3.13,
    dataclasses have no `__replace__`, so `dataclasses.replace` copies them.

    Args:
        obj: A dataclass, such as any `@pytree` object, or an object with `__replace__`.
        **changes: The new values, by field name.

    Returns:
        The copy.

    Raises:
        TypeError: If `obj` is a class, or is neither a dataclass nor has `__replace__`,
            or if `changes` names a field `obj` lacks.
    """

    if isinstance(obj, type):
        raise TypeError(f"replace takes an instance, got the class {obj.__qualname__} (a type)")

    if isinstance(obj, _HasReplace):
        return obj.__replace__(**changes)

    if dataclasses.is_dataclass(obj):
        return dataclasses.replace(obj, **changes)

    raise TypeError(
        f"replace needs a dataclass or an object with __replace__, got {type(obj).__name__}"
    )


def _is_default(f: dataclasses.Field[Any], value: Any) -> bool:
    if f.default is not dataclasses.MISSING:
        default = f.default
    elif f.default_factory is not dataclasses.MISSING:
        default = f.default_factory()
    else:
        return False

    try:
        same = value == default
    except Exception:  # noqa: BLE001  # a tensor against a default: not comparable
        return False

    return same is True


def _compact_repr(self: Any) -> str:
    """`Name(field=value, ...)` with the fields at their defaults left out, as `nn.Module`."""

    shown = ", ".join(
        f"{f.name}={getattr(self, f.name)!r}"
        for f in dataclasses.fields(self)
        if f.repr and not _is_default(f, getattr(self, f.name))
    )

    return f"{type(self).__qualname__.rsplit('.', 1)[-1]}({shown})"


def tree_map(fn: Callable[..., Any], tree: Any, *rest: Any) -> Any:
    """Apply `fn` to the leaves of `tree`.

    Args:
        fn: Called on each leaf of `tree`, followed by the matching leaves of `rest`.
        tree: The tree.
        *rest: Trees with the same structure as `tree`.

    Returns:
        A tree like `tree` holding the results.
    """

    return _pt.tree_map(fn, tree, *rest)


def tree_leaves(tree: Any) -> list[Any]:
    """Flat list of the leaves of `tree`.

    Args:
        tree: The tree.

    Returns:
        The leaves. Static fields are excluded.
    """

    return _pt.tree_leaves(tree)


def tree_leaves_with_path(tree: Any) -> list[tuple[str, Any]]:
    """The leaves of `tree`, each with its path.

    Args:
        tree: The tree.

    Returns:
        `(path, leaf)` pairs, the path as a string (e.g. `.curvature.sum['0.weight']`).
    """

    return [(_pt.keystr(path), leaf) for path, leaf in _pt.tree_flatten_with_path(tree)[0]]


def tree_map_with_path(fn: Callable[[str, Any], Any], tree: Any) -> Any:
    """Apply `fn(path, leaf)` to the leaves of `tree`.

    Args:
        fn: Called with each leaf's path (a string, as in `tree_leaves_with_path`) and the
            leaf.
        tree: The tree.

    Returns:
        A tree like `tree` holding the results.
    """

    return _pt.tree_map_with_path(lambda path, leaf: fn(_pt.keystr(path), leaf), tree)


def _opaque(x: Any) -> bool:
    """Whether `x` is a mapping torch's pytree treats as a leaf.

    That is any `Mapping` whose type is not a registered node (a `UserDict`, a transformers
    `BatchEncoding`, a dict subclass).
    """

    return isinstance(x, Mapping) and type(x) not in _pt.SUPPORTED_NODES


def as_pytree(tree: Any) -> Any:
    """Turn each mapping that torch's pytree would treat as a leaf into a plain `dict`.

    This works at any depth, so `vmap` and `tree_map` see the mapping's tensors.

    Args:
        tree: The tree.

    Returns:
        The converted tree. A tree without such a mapping comes back as it is.
    """

    if not any(_opaque(x) for x in _pt.tree_leaves(tree, is_leaf=_opaque)):
        return tree

    def plain(x: Any) -> Any:
        if not _opaque(x):
            return x

        return {k: as_pytree(v) for k, v in cast(Mapping[Any, Any], x).items()}

    return _pt.tree_map(plain, tree, is_leaf=_opaque)


def same_tree(a: Any, b: Any) -> bool:
    """Whether two pytrees have the same structure and the same leaf values.

    Two floating tensor leaves compare by value in the lower precision of the two, so a
    float32 and a float64 tensor of the same number are the same. Other tensor pairs compare
    in their promoted dtype, and other leaves with `==`.

    Args:
        a: A pytree.
        b: Another pytree.

    Returns:
        True when the structures (static fields included) and every leaf agree.
    """

    leaves_a, spec_a = _pt.tree_flatten(a)
    leaves_b, spec_b = _pt.tree_flatten(b)

    if spec_a != spec_b:
        return False

    for u, v in zip(leaves_a, leaves_b, strict=True):
        if isinstance(u, torch.Tensor) and isinstance(v, torch.Tensor):
            if u.shape != v.shape:
                return False

            # Two floats compare in the lower precision; anything else in the promoted dtype,
            # so an integer 1 never equals a float 1.5.
            if u.is_floating_point() and v.is_floating_point():
                low = u.dtype if u.element_size() <= v.element_size() else v.dtype
            else:
                low = torch.promote_types(u.dtype, v.dtype)

            if not torch.equal(u.detach().to(low), v.detach().to(low).to(u.device)):
                return False
        elif isinstance(u, torch.Tensor) or isinstance(v, torch.Tensor) or u != v:
            return False

    return True


@runtime_checkable
class _ArrayLike(Protocol):
    """An array that is not a tensor (a NumPy array, say)."""

    def __array__(self, *args: Any, **kwargs: Any) -> Any: ...


def as_inputs(inputs: Any, what: str) -> Any:
    """Inputs of a prediction as a pytree, with no array that isn't a tensor.

    A mapping that torch's pytree treats as a leaf becomes a `dict` (see `as_pytree`).
    Leaves that are not arrays (an `int` time step, say) pass as they are.

    ```python
    inputs = lk.core.as_inputs(inputs, "my_predictive")
    ```

    Args:
        inputs: A tensor, or a pytree of them (a mapping, say).
        what: The name of the caller, for the error.

    Returns:
        The inputs, after `as_pytree`.

    Raises:
        TypeError: A leaf is an array but not a tensor (a NumPy array, say).
    """

    tree = as_pytree(inputs)

    for path, leaf in _pt.tree_flatten_with_path(tree)[0]:
        if isinstance(leaf, torch.Tensor) or not isinstance(leaf, _ArrayLike):
            continue

        where = f" at {_pt.keystr(path).removeprefix('[').removesuffix(']')}" if path else ""

        raise TypeError(
            f"{what} takes inputs as a tensor or a mapping of tensors, got "
            f"{type(leaf).__name__}{where}; convert it with torch.as_tensor"
        )

    return tree
