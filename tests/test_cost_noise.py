"""Predictives and tuners that stay within their cost and don't turn noisy on their own."""

import warnings

import pytest
import torch
from torch import nn

import laplacekit as lk


class _Branchy(nn.Module):
    """A classifier with data-dependent control flow, so `vmap` refuses it."""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(4, 16), nn.Tanh())
        self.head = nn.Linear(16, 3)

    def forward(self, x):
        h = self.body(x)

        if h.sum() > 1e9:  # never true, but vmap can't tell
            h = h * 0

        return self.head(h)


def _branchy_post():
    torch.manual_seed(0)
    x, y = torch.randn(64, 4), torch.randint(0, 3, (64,))
    model = _Branchy().eval()
    post = lk.laplace(model, [(x, y)], lk.Categorical(), hessian_approx=lk.KFAC())

    return post, x, y


# --- no silent switch to sampled outputs (issue #12) --------------------------------------


def test_default_predictive_says_when_it_samples_for_lack_of_vmap():
    post, x, _ = _branchy_post()

    assert not post.caps.vmap

    with pytest.warns(UserWarning, match=r"lacks vmap.*samples 64.*generator.*n_samples=64"):
        lk.predict(post, x[:4])


def test_predict_outputs_says_when_it_samples_for_lack_of_vmap():
    post, x, _ = _branchy_post()

    with pytest.warns(UserWarning, match=r"lacks vmap.*samples 64.*n_samples=64"):
        lk.predict_outputs(post, x[:4])


def test_sampled_outputs_stay_available_on_request():
    post, x, _ = _branchy_post()
    g = lambda: torch.Generator().manual_seed(0)  # noqa: E731

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # an explicit choice doesn't warn
        a = lk.predict(post, x[:4], lk.Linearized(n_samples=16), generator=g()).probs
        b = lk.predict(post, x[:4], lk.Linearized(n_samples=16), generator=g()).probs

    torch.testing.assert_close(a, b)


# --- objectives with sampled predictives (issue #13) --------------------------------------


@pytest.mark.parametrize(
    "make",
    [
        lambda val, m, g: lk.objectives.predictive_nll(val, m, generator=g),
        lambda val, m, g: lk.objectives.brier(val, m, generator=g),
        lambda val, m, g: lk.objectives.ece(val, m, generator=g),
    ],
    ids=["nll", "brier", "ece"],
)
def test_a_sampled_objective_draws_the_same_on_every_call(make):
    post, x, y = _branchy_post()
    objective = make([(x[:32], y[:32]), (x[32:], y[32:])], lk.Linearized(n_samples=16), None)

    first = objective(post)

    torch.testing.assert_close(objective(post), first)

    other = lk.replace(post, prior=lk.priors.Isotropic(torch.tensor(3.0)))

    assert not torch.equal(objective(other), first)


def test_minimize_moves_on_a_sampled_objective():
    torch.manual_seed(0)
    x = torch.randn(200, 4)
    y = (x[:, 0] > 0).long() + (x[:, 1] > 0).long()
    model = _Branchy()
    opt = torch.optim.Adam(model.parameters(), 1e-2)

    for _ in range(300):
        opt.zero_grad()
        nn.functional.cross_entropy(model(x), y).backward()
        opt.step()

    model.eval()
    xv = 2 * torch.randn(200, 4)
    yv = (xv[:, 0] > 0).long() + (xv[:, 1] > 0).long()
    post = lk.laplace(
        model,
        [(x, y)],
        lk.Categorical(),
        hessian_approx=lk.KFAC(),
        prior=lk.priors.Isotropic(torch.tensor(0.01)),
        hyper_tuner=None,
    )
    nll = lk.objectives.predictive_nll([(xv, yv)], lk.Linearized(n_samples=32))

    tuned = lk.tune(post, lk.Minimize(nll))

    assert 1.0 < float(tuned.prior.prior_precision) < 100.0
    assert float(nll(tuned)) < float(nll(post))


# --- a trial point that fails (issue #13) -------------------------------------------------


def test_minimize_rejects_a_trial_point_that_fails():
    post, _, _ = _branchy_post()
    start = lk.replace(post, prior=lk.priors.Isotropic(torch.tensor(1000.0)))

    def objective(p):
        lam = p.prior.prior_precision

        if float(lam.detach()) < 1e-3:
            raise ValueError("negative logit variances")

        return lam.log()  # falls without end as lam goes to 0

    tuned = lk.tune(start, lk.Minimize(objective))
    lam = float(tuned.prior.prior_precision)

    assert 1e-3 <= lam < 1.0


def test_minimize_raises_when_the_start_fails():
    post, _, _ = _branchy_post()

    def objective(p):
        raise ValueError("negative logit variances")

    with pytest.raises(ValueError, match="negative logit variances"):
        lk.tune(post, lk.Minimize(objective))


# --- exact outputs within a memory budget (issue #8) --------------------------------------


def _mlp_post():
    torch.manual_seed(0)
    x, y = torch.randn(64, 6), torch.randint(0, 4, (64,))
    model = nn.Sequential(nn.Linear(6, 12), nn.Tanh(), nn.Linear(12, 4)).eval()
    post = lk.laplace(
        model, [(x, y)], lk.Categorical(), subset=lk.subsets.all, hessian_approx=lk.KFAC()
    )

    return post, x


def test_exact_outputs_in_groups_of_one_input_match(monkeypatch):
    post, x = _mlp_post()
    want = lk.predict_outputs(post, x[:9], n_samples="exact").cov.per_input()

    monkeypatch.setattr("laplacekit.core.posteriors._JACOBIAN_ENTRIES", 1)
    got = lk.predict_outputs(post, x[:9], n_samples="exact", chunk_size=3).cov.per_input()

    torch.testing.assert_close(got, want)


def test_exact_outputs_match_a_dense_jacobian():
    post, x = _mlp_post()
    names = list(post.mean)

    def f(*flat):
        params = dict(zip(names, flat, strict=True))
        return post.model(params, x[:5])

    jac = torch.autograd.functional.jacobian(f, tuple(post.mean[k] for k in names))
    j = torch.cat([jac[i].reshape(5, 4, -1) for i in range(len(names))], dim=2)
    sigma = torch.stack(
        [
            torch.cat([v.reshape(-1) for v in post.cov_mv(_unit(post, i)).values()])
            for i in range(j.shape[-1])
        ],
        dim=1,
    )
    want = j @ sigma @ j.mT

    got = lk.predict_outputs(post, x[:5], n_samples="exact").cov.per_input()

    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)


def _unit(post, i):
    """The i-th unit vector of the flat parameters, as a parameter mapping."""

    out, start = {}, 0

    for k, v in post.mean.items():
        e = torch.zeros(v.numel(), dtype=v.dtype)

        if start <= i < start + v.numel():
            e[i - start] = 1.0

        out[k], start = e.reshape(v.shape), start + v.numel()

    return out


_PEAK = """
import resource, sys
import torch
from torch import nn
import laplacekit as lk

torch.manual_seed(0)
x, y = torch.randn(200, 784), torch.randint(0, 10, (200,))
model = nn.Sequential(nn.Linear(784, 100), nn.ReLU(), nn.Linear(100, 10))
post = lk.laplace(
    model, [(x, y)], lk.Categorical(), subset=lk.subsets.all,
    hessian_approx=lk.KFAC(), hyper_tuner=None,
)
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
for n in sys.argv[1:]:
    lk.predict(post, torch.randn(int(n), 784))
    print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before)
"""


def test_exact_predict_memory_does_not_grow_with_the_batch():
    import subprocess
    import sys

    # One process, the small batch first: the peak only grows, so the second number is the
    # larger batch's peak over the same baseline.
    out = subprocess.run(
        [sys.executable, "-c", _PEAK, "20", "160"], capture_output=True, text=True, check=True
    )
    small, large = (int(n) for n in out.stdout.split()[-2:])  # KiB on Linux

    assert large < 1.5 * small + 100_000, (small, large)


def test_restarts_share_the_iteration_cap():
    post, _, _ = _branchy_post()
    start = lk.replace(post, prior=lk.priors.Isotropic(torch.tensor(1000.0)))
    calls = []

    def objective(p):
        calls.append(1)
        lam = p.prior.prior_precision

        if float(lam.detach()) < 1e-3:
            raise ValueError("negative logit variances")

        return lam.log()

    lk.tune(start, lk.Minimize(objective, n_steps=3))

    # L-BFGS evaluates at most 1.25 times per iteration over the shared 3 iterations,
    # plus the one failed trial that ends each attempt.
    from laplacekit.core.tuning import _RESTARTS

    assert len(calls) <= 3 * 1.25 + _RESTARTS


def test_one_prediction_warns_once_at_the_call():
    post, x, _ = _branchy_post()

    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        lk.predict(post, x[:4])

    mine = [w for w in seen if "lacks vmap" in str(w.message)]

    assert len(mine) == 1
    assert mine[0].filename == __file__


def test_a_group_keeps_both_buffers_within_the_budget():
    from laplacekit.core.posteriors import _JACOBIAN_ENTRIES, _input_group

    for n, chunk, p in [(1000, 256, 65536), (1000, 10, 79510), (3, 4, 10)]:
        group = _input_group(n, chunk, p)

        assert 1 <= group <= n
        assert group == 1 or 2 * group * chunk * p <= _JACOBIAN_ENTRIES


def test_minimize_rejects_an_infinite_trial_without_a_graph():
    post, _, _ = _branchy_post()
    start = lk.replace(post, prior=lk.priors.Isotropic(torch.tensor(1000.0)))

    def objective(p):
        lam = p.prior.prior_precision

        if float(lam.detach()) < 1e-3:
            return torch.tensor(float("inf"))

        return lam.log()

    tuned = lk.tune(start, lk.Minimize(objective))

    assert 1e-3 <= float(tuned.prior.prior_precision) < 1.0
