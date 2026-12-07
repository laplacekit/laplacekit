"""A class that inherits a protocol must implement its required methods, or it can't be built."""

import inspect

import torch
from typing_extensions import is_protocol

import laplacekit as lk
import laplacekit.core as core

PROTOCOLS = [
    obj for name in core.__all__ if inspect.isclass(obj := getattr(core, name)) and is_protocol(obj)
]
ABSTRACT = [p for p in PROTOCOLS if p.__abstractmethods__]


def test_a_subclass_missing_a_method_cannot_be_built():
    assert core.Likelihood.__abstractmethods__ == {"log_prob"}
    assert len(ABSTRACT) >= 20, [p.__name__ for p in ABSTRACT]

    buildable = []

    for protocol in ABSTRACT:
        missing = type(f"Incomplete{protocol.__name__}", (protocol,), {})

        try:
            missing()
        except TypeError as e:
            if "abstract method" not in str(e):
                buildable.append(f"{protocol.__name__}: {e}")
        else:
            buildable.append(protocol.__name__)

    assert not buildable, buildable


def test_a_complete_subclass_and_a_plain_class_both_work():
    class Inherited(lk.core.Likelihood):
        def log_prob(self, f, y):
            return -(f - y).square().sum(-1)

    class Plain:
        def log_prob(self, f, y):
            return -(f - y).square().sum(-1)

    f = torch.zeros(3, 2)

    for lik in (Inherited(), Plain()):
        assert isinstance(lik, lk.core.Likelihood)
        assert lik.log_prob(f, f).shape == (3,)
