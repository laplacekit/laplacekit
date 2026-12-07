"""Every test starts from `torch.manual_seed(0)`.

Unseeded draws (`generator=None`) come from torch's global RNG, so a test's numbers
would otherwise depend on the tests that ran before it.

Under pytest-xdist (`make test`), each worker uses one torch thread. The workers already
fill the CPUs, and torch's default of one thread per core in every worker would
oversubscribe them.
"""

import os

import pytest
import torch

if "PYTEST_XDIST_WORKER" in os.environ:
    torch.set_num_threads(1)


@pytest.fixture(autouse=True)
def _seed_torch() -> None:
    torch.manual_seed(0)
