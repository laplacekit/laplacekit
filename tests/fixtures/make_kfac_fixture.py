"""Write `kfac_curvlinops.pt` and `kfac_posterior_1_4.lk` with the Curvlinops KFAC.

Run once, in a checkout where `lk.KFAC` is still the Curvlinops adapter (laplacekit 1.4),
with this script and `tests/test_kfac_fixture.py` copied in:

    uv run python tests/fixtures/make_kfac_fixture.py

It stops, leaving both files as they are, when `lk.KFAC` is another implementation.

`kfac_curvlinops.pt` holds `run_case` for every case of `tests/test_kfac_fixture.py`
and the predictive probabilities of the saved posterior on 8 fixed inputs.
"""

import sys
from pathlib import Path
from typing import cast

import torch
from torch import Tensor

sys.path.insert(0, str(Path(__file__).parent.parent))

from test_kfac_fixture import CASES, NUMBERS, POSTERIOR, posterior_setup, run_case  # noqa: E402

import laplacekit as lk  # noqa: E402


def main() -> None:
    if lk.KFAC.__module__ != "laplacekit.curvlinops":
        sys.exit(f"lk.KFAC comes from {lk.KFAC.__module__}, not the Curvlinops adapter")

    cases = {case: run_case(case) for case in CASES}

    model, data, x = posterior_setup()
    post = lk.laplace(
        model, data, lk.Categorical(), subset=lk.subsets.all, hessian_approx=lk.KFAC()
    )
    pred = lk.predict(post, x)

    assert isinstance(pred, torch.distributions.Categorical)

    probs = cast(Tensor, pred.probs)  # a lazy_property in the stubs

    lk.save(post, POSTERIOR)
    torch.save({"cases": cases, "posterior_probs": probs.detach().clone()}, NUMBERS)


if __name__ == "__main__":
    main()
