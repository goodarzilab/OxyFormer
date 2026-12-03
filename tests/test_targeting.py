"""Independent synthetic references for weighted, frozen-nuisance targeting."""
from dataclasses import replace

import numpy as np
import pytest
import torch
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit

from oxyformer.estimation.targeting import (
    cv_tmle, fit_fluctuation, fit_weighted_intercept, fit_weighted_intercept_logistic, fluctuation_loss,
    logistic_boundary_ratio)
from oxyformer.provenance import ContractError
from test_scores import make_fixture


def arrays(likelihood):
    y = np.array([0., 1., 0., 1., 1., 0.])
    mu = np.array([.2, .35, .6, .3, .45, .8])
    md = np.array([.3, .4, .55, .6, .7, .5])
    if likelihood == "identity":
        y, mu, md = 3 + 4*y, 2 + 3*mu, 4 + 3*md
    elif likelihood == "poisson":
        y, mu, md = y * .025, mu * .012, md * .014
    r = np.array([0., .4, 1.7, .8, 2.2, 1.1])
    rd = np.array([.7, 1.6, .2, 2.4, 1.3, .6])
    w = np.array([1., 3., 2., 7., 4., 1.])
    population = np.array([100., 800., 40., 1200., 200., 3200.]) if likelihood == "poisson" else None
    return mu, md, r, rd, y, w, population


@pytest.mark.parametrize("likelihood", ["identity", "logistic", "poisson"])
def test_proper_loss_derivative_finite_difference_and_independent_autograd(likelihood):
    mu, md, r, rd, y, w, population = arrays(likelihood)
    epsilon, step = .173, 1e-5
    t = torch.tensor(epsilon, dtype=torch.float64, requires_grad=True)
    tm, tr, ty, tw = [torch.tensor(v, dtype=torch.float64) for v in (mu, r, y, w)]
    if likelihood == "identity":
        prediction = tm + t * tr
        loss = (tw * .5 * (ty - prediction)**2).sum() / tw.sum()
    elif likelihood == "logistic":
        eta = torch.logit(tm) + t * tr
        prediction = torch.sigmoid(eta)
        loss = (tw * torch.nn.functional.binary_cross_entropy_with_logits(eta, ty, reduction="none")).sum()/tw.sum()
    else:
        # Independently differentiate the actual count likelihood with offset,
        # not the reduced rate expression in the implementation.
        tn = torch.tensor(population, dtype=torch.float64)
        counts = tn * ty
        eta = torch.log(tn) + torch.log(tm) + t * tr
        prediction = torch.exp(eta) / tn
        loss = (tw / tn * (torch.exp(eta) - counts*eta + torch.lgamma(counts+1))).sum()/tw.sum()
    loss.backward()
    residual = -float((tw * tr * (ty - prediction)).sum().detach() / tw.sum())
    def objective(e):
        return fluctuation_loss(e, mu, r, y, w, likelihood, population=population)
    numerical = (objective(epsilon + step) - objective(epsilon - step)) / (2*step)
    assert numerical == pytest.approx(residual, rel=2e-7, abs=2e-10)
    assert t.grad.item() == pytest.approx(residual, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("likelihood", ["identity", "logistic", "poisson"])
def test_shifted_ratio_and_residual_corrected_influence(likelihood):
    mu, md, r, rd, y, w, population = arrays(likelihood)
    result = fit_fluctuation(mu, md, r, rd, y, w, likelihood, population=population)
    # Reference optimizer uses explicit loss, not the production loss/moment.
    def means(base, ratio, e):
        if likelihood == "identity":
            return base + e*ratio
        if likelihood == "logistic":
            return expit(logit(base) + e*ratio)
        return base * np.exp(e*ratio)
    def objective(e):
        pred = means(mu, r, e)
        if likelihood == "identity":
            loss = .5 * (y-pred)**2
        elif likelihood == "logistic":
            loss = -y*np.log(pred) - (1-y)*np.log1p(-pred)
        else:
            n, d = population, population*y
            loss = (n*pred - d*np.log(n*pred))/n
        return np.average(loss, weights=w)
    reference = minimize_scalar(objective, bounds=(-2, 3), method="bounded", options={"xatol": 1e-12})
    assert reference.success
    assert result.epsilon == pytest.approx(reference.x, abs=1e-6)
    shifted = means(md, rd, result.epsilon)
    factual = means(mu, r, result.epsilon)
    assert_allclose(result.mu_d, shifted, rtol=1e-13, atol=1e-13)
    assert not np.allclose(shifted, means(md, r, result.epsilon))
    expected_value = np.average(shifted-y, weights=w)
    expected_score = shifted-y+r*(y-factual)
    assert result.value == pytest.approx(expected_value, abs=1e-13)
    assert_allclose(result.scores, expected_score, atol=1e-13)
    assert_allclose(result.influence, w/w.sum()*(expected_score-expected_value), atol=1e-13)
    assert abs(result.moment) < 1e-12
    assert result.score_gap == pytest.approx(result.moment, abs=1e-13)
    assert sum(result.influence) == pytest.approx(result.moment, abs=1e-13)
    assert abs(result.epsilon) > .01


def test_normalized_poisson_exposure_is_not_target_mass():
    mu, md, r, rd, y, w, population = arrays("poisson")
    first = fit_fluctuation(mu, md, r, rd, y, w, "poisson", population=population)
    # Changing N while holding D/N and target mass fixed changes only loss constants.
    second = fit_fluctuation(mu, md, r, rd, y, w, "poisson", population=population[::-1]*10)
    assert first == second
    wrong = fit_fluctuation(mu, md, r, rd, y, w*population, "poisson", population=population)
    assert first.epsilon != pytest.approx(wrong.epsilon)
    assert first.value != pytest.approx(wrong.value)
    with pytest.raises(ContractError, match="population exposure required"):
        fit_fluctuation(mu, md, r, rd, y, w, "poisson")


@pytest.mark.parametrize("likelihood,y,sign", [("logistic", 0., -1), ("logistic", 1., 1), ("poisson", 0., -1)])
def test_boundary_optima_and_zero_ratios(likelihood, y, sign):
    result = fit_fluctuation([.3,.5], [.2,.4], [1,0], [0,2], [y,1-y], [1,2], likelihood,
                             population=[100,10] if likelihood == "poisson" else None)
    assert result.epsilon == sign*np.inf
    assert result.status == "boundary"
    assert result.mu_a == (y, .5)
    assert result.mu_d == (.2, y)
    assert result.moment == 0


def test_flat_moment_is_flagged_without_fabricating_an_update():
    result = fit_fluctuation([1,2], [3,4], [0,0], [1,2], [9,8], [1,1], "identity")
    assert result.status == "flat"
    assert result.epsilon == 0
    assert result.mu_d == (3,4)


@pytest.mark.parametrize("likelihood", ["identity", "logistic", "poisson"])
def test_identity_policy_exact_zero_and_input_arrays_unchanged(likelihood):
    mu, md, r, rd, y, w, population = arrays(likelihood)
    copies = [x.copy() for x in (mu,md,r,rd,y,w)]
    result = fit_fluctuation(mu, md, r, rd, y, w, likelihood, population=population, identity=True)
    assert result.value == result.epsilon == result.moment == result.score_gap == 0
    assert result.scores == result.influence == (0.,)*len(mu)
    assert result.status == "identity"
    for old, new in zip(copies, (mu,md,r,rd,y,w)):
        assert_array_equal(old, new)


def run_fixture(fixture):
    p, data, split, n, weights = fixture
    return cv_tmle(n, data, weights, "identity", n.spec, split=split, policy=p)


def test_pooled_epsilon_seed_averaging_original_id_alignment_and_frozen_inputs():
    fixture = make_fixture()
    p, data, split, n, weights = fixture
    before = n.to_json()
    result = run_fixture(fixture)
    y_by_id = dict(zip(data.manifest.original_ids, data.column("y")))
    qs = np.array([weights[oid] for oid in split.original_ids], dtype=float)
    qs /= qs.sum()
    references, effects, influences = [], [], []
    for seed, diagnostic in result.by_seed:
        idx = [next(i for i, pair in enumerate(zip(n.original_ids,n.seed_ids)) if pair == (oid,seed))
               for oid in split.original_ids]
        mu, md, r, rd = [np.asarray(getattr(n,f))[idx] for f in ("mu_a","mu_d","r_a","r_d")]
        y = np.array([y_by_id[oid] for oid in split.original_ids])
        epsilon = np.sum(qs*r*(y-mu))/np.sum(qs*r*r)
        assert diagnostic.epsilon == pytest.approx(epsilon)
        effect = qs @ (md+epsilon*rd-y)
        h = md+epsilon*rd + r*(y-mu-epsilon*r)-y
        references.append(h)
        effects.append(effect)
        influences.append(qs*(h-effect))
    estimate = result.estimate
    assert len(result.by_seed) == len(split.seed_ids)
    assert estimate.original_ids == split.original_ids
    assert len(estimate.influence) == 4  # not four observations times two seeds
    assert_allclose(estimate.scores, np.mean(references,axis=0))
    assert_allclose(estimate.influence, np.mean(influences,axis=0))
    assert estimate.value == pytest.approx(np.mean(effects))
    assert estimate.standard_error is None
    assert estimate.from_json(estimate.to_json()) == estimate
    assert n.to_json() == before
    # Shuffle/interleave the OOF product without changing any original identity.
    order = [5,0,7,2,4,1,6,3]
    fields = ("original_ids","fold_ids","seed_ids","mu_a","mu_d","r_a","r_d","origin_weights")
    shuffled = replace(n, **{f: tuple(getattr(n,f)[i] for i in order) for f in fields})
    again = run_fixture((p,data,split,shuffled,weights)).estimate
    assert again.value == estimate.value
    assert again.scores == estimate.scores and again.influence == estimate.influence


def test_registered_identical_seed_does_not_multiply_observations_or_change_variance():
    from oxyformer.estimation.covariance import align_estimates, cluster_covariance
    p,data,split,n,w = make_fixture()
    fields = ("original_ids","fold_ids","mu_a","mu_d","r_a","r_d","origin_weights")
    repeated = replace(n, **{f: getattr(n,f)[:4]*2 for f in fields})
    multi = run_fixture((p,data,split,repeated,w)).estimate
    single_split = replace(split, seed_ids=(1103,))
    single = replace(n, **{f: getattr(n,f)[:4] for f in fields}, seed_ids=(1103,)*4,
                     lineage=replace(n.lineage, split_hash=single_split.content_hash))
    one = run_fixture((p,data,single_split,single,w)).estimate
    assert multi.value == one.value and multi.influence == one.influence
    groups = dict(zip(split.original_ids,("c1","c1","c2","c2")))
    def variance(e):
        return cluster_covariance(align_estimates({"y":e}),groups,interpretation="geographic_process").matrix
    assert variance(multi) == variance(one)


def test_artifact_identity_is_exact_and_boundary_checks_still_apply():
    fixture = make_fixture(delta=0)
    result = run_fixture(fixture).estimate
    assert result.value == 0
    assert result.scores == result.influence == (0.,)*4
    p,data,split,n,w = fixture
    with pytest.raises(ContractError,match="policy_id mismatch"):
        run_fixture((replace(p,delta_mmhg=2),data,split,n,w))
    with pytest.raises(ContractError,match="origin weight mismatch"):
        run_fixture((p,data,split,n,dict(w,o1=5)))
    fields = ("original_ids","fold_ids","seed_ids","mu_a","mu_d","r_a","r_d","origin_weights")
    partial = replace(n, **{f:getattr(n,f)[:4] for f in fields})
    with pytest.raises(ContractError,match="incomplete original ID/seed coverage"):
        run_fixture((p,data,split,partial,w))


@pytest.mark.parametrize("likelihood,field,value", [
    ("logistic","mu_a",[0]*6), ("logistic","outcomes",[.5]*6),
    ("poisson","population",[0]*6), ("poisson","mu_d",[-1]*6),
    ("identity","r_d",[-1]*6), ("identity","r_a",[np.nan]*6),
])
def test_invalid_likelihood_inputs_rejected(likelihood,field,value):
    mu,md,r,rd,y,w,pop = arrays(likelihood)
    args = dict(mu_a=mu,mu_d=md,r_a=r,r_d=rd,outcomes=y,weights=w,likelihood=likelihood,population=pop)
    args[field] = value
    with pytest.raises(ContractError):
        fit_fluctuation(**args)


def test_identity_bypasses_link_domain_and_population_requirements():
    binary = fit_fluctuation([0,1],[1,0],[1,2],[2,1],[0,1],[1,2],"logistic",identity=True)
    rate = fit_fluctuation([0,0],[1,2],[1,2],[2,1],[0,0],[1,2],"poisson",identity=True)
    for result in (binary,rate):
        assert result.value == 0 and result.influence == (0.,0.)
        assert result.status == "identity"


# ---------------------------------------------------------------------------
# Weighted-intercept TMLE (Diaz et al. 2023 / lmtp; Milestone D audit C3)
# ---------------------------------------------------------------------------

def test_weighted_intercept_logistic_is_the_weighted_offset_logistic_mle():
    mu, md, r, _, y, w, _ = arrays("logistic")
    f = fit_weighted_intercept_logistic(mu, md, r, y, w)
    q = w / w.sum()
    # Independent reference: minimise the q * r_a weighted Bernoulli loss over the offset intercept.
    loss = lambda e: float((q * r) @ (np.logaddexp(0, logit(mu) + e) - y * (logit(mu) + e)))  # noqa: E731
    ref = minimize_scalar(loss, bounds=(-20, 20), method="bounded", options=dict(xatol=1e-12)).x
    assert f.epsilon == pytest.approx(ref, abs=1e-7) and f.status == "converged"
    assert_allclose(f.mu_a, expit(logit(mu) + f.epsilon), rtol=1e-13)
    assert_allclose(f.mu_d, expit(logit(md) + f.epsilon), rtol=1e-13)
    assert abs(float((q * r) @ (y - np.asarray(f.mu_a)))) < 1e-12           # the score equation
    assert f.value == pytest.approx(float(q @ (np.asarray(f.mu_d) - y)), rel=1e-14)
    assert f.score_gap == pytest.approx(0.0, abs=1e-12) and sum(f.influence) == pytest.approx(0.0, abs=1e-12)
    assert ((np.asarray(f.mu_d) > 0) & (np.asarray(f.mu_d) < 1)).all()
    # No shifted ratio enters at all, and the result is invariant to the weights' scale.
    g = fit_weighted_intercept(mu, md, r, y, 5.0 * w, "logistic")
    assert g.epsilon == pytest.approx(f.epsilon, rel=1e-12) and g.value == pytest.approx(f.value, rel=1e-12)


def test_weighted_intercept_identity_closed_form_is_the_hajek_value():
    mu, md, r, _, y, w, _ = arrays("identity")
    f = fit_weighted_intercept(mu, md, r, y, w, "identity")
    q = w / w.sum()
    eps = float((q * r) @ (y - mu) / (q @ r))
    assert f.epsilon == pytest.approx(eps, rel=1e-14)
    hajek = float(q @ (md - mu)) + float((q * r) @ (y - mu)) / float(q @ r) - float(q @ (y - mu))
    assert f.value == pytest.approx(hajek, rel=1e-13)


def test_weighted_intercept_logistic_clips_boundary_means_and_reports_boundary_optima():
    mu, md, r, _, y, w, _ = arrays("logistic")
    mu2, md2 = mu.copy(), md.copy()
    mu2[1], md2[3] = 1.0, 0.0                                              # saturated Q predictions
    f = fit_weighted_intercept_logistic(mu2, md2, r, y, w, clip=1e-6)
    assert np.isfinite(f.epsilon) and np.isfinite(f.value)
    assert_allclose(f.mu_a, expit(logit(np.clip(mu2, 1e-6, 1 - 1e-6)) + f.epsilon), rtol=1e-12)
    zeros = fit_weighted_intercept_logistic(mu, md, r, np.zeros(6), w)
    assert zeros.epsilon == -np.inf and zeros.status == "boundary" and set(zeros.mu_d) == {0.0}
    ones = fit_weighted_intercept_logistic(mu, md, r, np.ones(6), w)
    assert ones.epsilon == np.inf and set(ones.mu_a) == {1.0}
    flat = fit_weighted_intercept_logistic(mu, md, np.zeros(6), y, w)
    assert flat.status == "flat" and flat.epsilon == 0.0
    with pytest.raises(ContractError, match="0 or 1"):
        fit_weighted_intercept_logistic(mu, md, r, y + 0.5, w)
    with pytest.raises(ContractError, match="identity or logistic"):
        fit_weighted_intercept(mu, md, r, y, w, "poisson")


def test_weighted_intercept_logistic_newton_and_brent_agree_on_extreme_ratios():
    rng = np.random.default_rng(4)
    n = 400
    mu = expit(rng.normal(-1.0, 1.5, n))
    md = np.clip(mu + rng.uniform(0, 0.05, n), 1e-3, 1 - 1e-3)
    y = (rng.random(n) < mu).astype(float)
    r = np.exp(rng.normal(0.0, 2.5, n))                                    # heavy-tailed ratios
    newton = fit_weighted_intercept_logistic(mu, md, r, y, np.ones(n))
    brent = fit_weighted_intercept(mu, md, r, y, np.ones(n), "logistic", max_newton=0)
    assert brent.status == "converged_brent"
    assert newton.epsilon == pytest.approx(brent.epsilon, abs=1e-9)
    assert newton.value == pytest.approx(brent.value, abs=1e-10)


def test_weighted_intercept_newton_accepts_only_what_the_final_guard_accepts():
    """Review counterexample (kimi): Newton stopped on sum(q r) = 5000 while the guard's scale was 1, then raised."""
    f = fit_weighted_intercept(np.array([1e-13, 1.0 - 1e-12]), np.array([1e-13, 1.0 - 1e-12]), np.array([1e4, 1.0]),
                               np.array([0.0, 1.0]), np.array([0.5, 0.5]), "logistic", clip=1e-12, tolerance=1e-10)
    size = max(1.0, 0.5 * 1.0, float(np.array([0.5, 0.5]) @ (np.array([1e4, 1.0]) * np.asarray(f.mu_a))))
    assert abs(f.moment) <= 1e-10 * size and np.isfinite(f.epsilon) and f.status.startswith("converged")
    assert f.epsilon == pytest.approx(0.5 * np.log(1e-4), abs=1e-3)       # 1e4 p1 = 1 - p2 near the clip
    capped = fit_weighted_intercept(np.array([1e-13, 1.0 - 1e-12]), np.array([1e-13, 1.0 - 1e-12]),
                                    np.array([1e4, 1.0]), np.array([0.0, 1.0]), np.array([0.5, 0.5]), "logistic",
                                    clip=1e-12, tolerance=1e-10, max_newton=1)   # Newton cannot finish: Brent does
    # The score is nearly flat here (slope ~1e-10 per unit eps), so both roots pass the same guard; the
    # targeted value they give is identical to machine precision.
    assert capped.status == "converged_brent" and capped.epsilon == pytest.approx(f.epsilon, abs=1e-3)
    assert capped.value == pytest.approx(f.value, abs=1e-12) and abs(capped.moment) <= 1e-10 * size


def test_weighted_intercept_max_newton_zero_goes_straight_to_brent():
    mu, md, r, _, y, w, _ = arrays("logistic")
    brent = fit_weighted_intercept(mu, md, r, y, w, "logistic", max_newton=0)
    newton = fit_weighted_intercept(mu, md, r, y, w, "logistic")
    assert brent.status == "converged_brent" and brent.iterations > 0
    assert newton.status == "converged" and brent.epsilon == pytest.approx(newton.epsilon, abs=1e-10)


@pytest.mark.parametrize("likelihood", ["identity", "logistic"])
def test_weighted_intercept_influence_is_the_exact_derivative_of_the_estimator(likelihood):
    """Review counterexample (terra): the correction term lacked the 1 / sum(q r) Hajek normalisation."""
    mu, md, r, _, y, w, _ = arrays(likelihood)
    f = fit_weighted_intercept(mu, md, r, y, w, likelihood)
    for i in range(len(y)):
        h = 1e-4                                   # central difference in log w_i
        up, down = w.copy(), w.copy()
        up[i], down[i] = w[i] * (1 + h), w[i] * (1 - h)
        derivative = (fit_weighted_intercept(mu, md, r, y, up, likelihood).value
                      - fit_weighted_intercept(mu, md, r, y, down, likelihood).value) / (2 * h)
        assert f.influence[i] == pytest.approx(derivative, rel=1e-5, abs=1e-9)    # w_i dpsi/dw_i
    if likelihood == "identity":
        q = w / w.sum()
        e, eps = y - mu, float((q * r) @ (y - mu) / (q @ r))
        hajek = (md - mu) + (r / (q @ r)) * (e - eps) - e
        assert_allclose(f.influence, q * (hajek - q @ hajek), rtol=1e-12, atol=1e-14)



BOUNDARY_CASES = {   # all positive-weight y == 0 -> eps = -inf ; all == 1 -> eps = +inf
    "zero": dict(mu_a=[0.2, 0.2], mu_d=[0.8, 0.8], y=[0.0, 1.0], kappa=(0.8 / 0.2) / (0.2 / 0.8), scores=[0.0, 15.0]),
    "one": dict(mu_a=[0.8, 0.8], mu_d=[0.2, 0.2], y=[1.0, 0.0], kappa=(0.8 / 0.2) / (0.2 / 0.8), scores=[0.0, -15.0]),
}


@pytest.mark.parametrize("case", sorted(BOUNDARY_CASES))
def test_weighted_intercept_boundary_scores_use_the_exact_logistic_limit(case):
    """Review round 4 counterexample (terra): mu (1 - mu) underflowed at eps = +-inf and kappa fell back to 1."""
    c = BOUNDARY_CASES[case]
    f = fit_weighted_intercept(c["mu_a"], c["mu_d"], [1.0, 1.0], c["y"], [1.0, 0.0], "logistic")
    assert f.status == "boundary" and np.isinf(f.epsilon) and f.value == 0.0
    assert_allclose(f.scores, c["scores"], atol=1e-12)                       # kappa = 16
    h = 1e-6                                                                  # directional derivative to row 1
    g = fit_weighted_intercept(c["mu_a"], c["mu_d"], [1.0, 1.0], c["y"], [1.0 - h, h], "logistic")
    assert (g.value - f.value) / h == pytest.approx(f.scores[1] - f.scores[0], rel=1e-3)
    ones = np.ones(2)
    assert logistic_boundary_ratio(ones, c["mu_d"], ones, ones, c["mu_a"], ones,
                                   -1 if case == "zero" else 1) == pytest.approx(c["kappa"])


def test_logistic_boundary_ratio_keeps_only_the_slowest_decaying_terms():
    one, half = np.ones(1), np.full(1, 0.5)
    assert logistic_boundary_ratio([2.0, 5.0], [0.5, 0.5], [1.0, 3.0], [1.0], [0.2], [1.0], -1) == pytest.approx(8.0)
    assert logistic_boundary_ratio(one, half, [2.0], one, half, one, -1) == 0.0      # numerator decays faster
    assert logistic_boundary_ratio(one, half, one, one, half, [2.0], -1) == np.inf   # not differentiable
    assert logistic_boundary_ratio([0.0], half, one, one, half, one, -1) == 0.0
    assert logistic_boundary_ratio(one, half, one, [0.0], half, one, 1) == 1.0



def test_weighted_intercept_is_invariant_to_rescaling_the_regression_weights():
    """astra: with q r_a summing to 1e-6 the max(1, .) guard stopped Newton at eps = 0; Brent found the root."""
    args = ([2e-6, 1 - 1e-6], [.5, .5], [1e-6, 1e-6], [0, 1], [1, 1])
    newton, brent = fit_weighted_intercept(*args), fit_weighted_intercept(*args, max_newton=0)
    assert brent.status == "converged_brent" and newton.status == "converged"
    # Exact root: logit(2e-6) + eps = -(logit(1 - 1e-6) + eps), i.e. eps = log(0.5 (1 - 2e-6) / (1 - 1e-6)) / 2.
    root = 0.5 * np.log(0.5 * (1 - 2e-6) / (1 - 1e-6))
    for f in (newton, brent):
        assert f.epsilon == pytest.approx(root, abs=1e-9)                         # -0.34657
        assert f.value == pytest.approx(expit(root) - 0.5, abs=1e-9)              # -0.08579
    assert newton.epsilon == pytest.approx(-0.34657, abs=1e-5) and newton.value == pytest.approx(-0.08579, abs=1e-5)
    for scale in (1e6, 1e-6, 3.0):                                    # rescaling r_a: same optimum and scores
        g = fit_weighted_intercept(args[0], args[1], [r * scale for r in args[2]], args[3], args[4])
        assert g.epsilon == pytest.approx(newton.epsilon, abs=1e-9)
        assert g.value == pytest.approx(newton.value, abs=1e-12)
        assert_allclose(g.scores, newton.scores, rtol=1e-7, atol=1e-12)
        w = fit_weighted_intercept(args[0], args[1], args[2], args[3], [scale, scale])   # and the target weights
        assert w.epsilon == pytest.approx(newton.epsilon, abs=1e-12)



def test_weighted_intercept_upper_clip_stays_below_one_for_tiny_clip():
    """astra: with clip = 1e-17, 1 - clip == 1.0 in float64 and logit(1) = inf broke the solve."""
    assert 1.0 - 1e-17 == 1.0
    f = fit_weighted_intercept([1, 1], [0.5, 0.5], [1, 1], [0, 1], [1, 1], clip=1e-17)
    assert np.isfinite(f.epsilon) and np.isfinite(f.value) and f.status.startswith("converged")
    assert max(f.mu_a) < 1.0 and f.mu_a[0] == pytest.approx(0.5, abs=1e-9)        # 0.5(0 - p) + 0.5(1 - p) = 0
    assert f.value == pytest.approx(-0.5, abs=1e-9)


def test_weighted_intercept_logistic_score_uses_the_complement_near_one():
    """astra: y - expit(eta) rounded 1 - expit(37.9) to 0.0, so with clip = 1e-17 Brent stopped at eps ~ 8e-15."""
    top = np.nextafter(1.0, 0.0)
    root = -(logit(top) + logit(1e-17)) / 2                       # 0.5 expit(-(a + e)) = 0.5 expit(b + e)
    assert 1.0 - expit(logit(top) + root) == 0.0                   # the float64 complement the old score used
    f = fit_weighted_intercept([1, 0], [.5, .5], [1, 1], [1, 0], [1, 1], clip=1e-17)
    assert f.status == "converged" and f.epsilon == pytest.approx(root, rel=1e-14)            # 1.20357
    assert f.value == pytest.approx(expit(root) - 0.5, rel=1e-14)                             # 0.26916
    term = expit(logit(1e-17) + root)                              # each score term at the root, ~3.3e-17
    assert abs(f.moment) <= 1e-6 * term and np.isfinite(f.scores).all() and np.isfinite(f.influence).all()


def test_fit_fluctuation_logistic_score_uses_the_complement_near_one():
    """The r_d clever-covariate fluctuation had the same y - expit(eta) discontinuity at mu_a = nextafter(1, 0)."""
    top = np.nextafter(1.0, 0.0)
    root = -(logit(top) + logit(1e-17)) / 2
    f = fit_fluctuation([top, 1e-17], [.5, .5], [1, 1], [1, 1], [1, 0], [1, 1], "logistic")
    assert f.epsilon == pytest.approx(root, rel=1e-12) and f.value == pytest.approx(expit(root) - 0.5, rel=1e-12)
