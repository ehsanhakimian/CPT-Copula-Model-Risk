#!/usr/bin/env python3
"""Decision-relevant copula comparison under cumulative prospect theory.

The script is deliberately data-source agnostic.  It accepts either
(i) a panel of prices (date + ticker columns) or (ii) a panel of daily
returns (date + ticker columns).  The empirical design is chronological:
model tuning is confined to training/validation observations and the
held-out block is evaluated sequentially.

Outputs compare copula models on two different axes:
  * statistical fit (held-out copula log score), and
  * economic decision loss (ex-post CPT regret of the portfolio chosen
    from the model forecast distribution).

No ESG data are required.  The purpose is to isolate the paper's main
mathematical question: when does dependence misspecification matter for
prospect-theoretic portfolio choice?
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import gammaln

EPS = 1e-8


@dataclass
class CPTParams:
    alpha_gain: float = 0.88
    alpha_loss: float = 0.88
    loss_aversion: float = 2.25
    gamma_gain: float = 0.61
    gamma_loss: float = 0.69
    reference: float = 0.0


def preference_params(name: str, reference: float = 0.0) -> CPTParams:
    """Three pre-specified regimes used in the robustness analysis."""
    name = name.lower()
    if name == "baseline":
        return CPTParams(reference=reference)
    if name == "high_distortion":
        return CPTParams(alpha_gain=0.88, alpha_loss=0.88, loss_aversion=2.25,
                         gamma_gain=0.45, gamma_loss=0.50, reference=reference)
    if name in {"linear_no_distortion", "expected_utility"}:
        return CPTParams(alpha_gain=1.0, alpha_loss=1.0, loss_aversion=1.0,
                         gamma_gain=1.0, gamma_loss=1.0, reference=reference)
    raise ValueError(f"Unknown preference regime: {name}")


def _weight_prelec_like(p: np.ndarray, gamma: float) -> np.ndarray:
    p = np.clip(np.asarray(p, float), EPS, 1.0 - EPS)
    num = p ** gamma
    den = (p ** gamma + (1.0 - p) ** gamma) ** (1.0 / gamma)
    return num / np.maximum(den, EPS)


def cpt_value(outcomes: np.ndarray, probs: np.ndarray | None = None,
              pars: CPTParams | None = None) -> float:
    pars = pars or CPTParams()
    x = np.asarray(outcomes, float) - pars.reference
    n = x.size
    if probs is None:
        probs = np.full(n, 1.0 / n)
    p = np.asarray(probs, float)
    p = p / p.sum()
    order = np.argsort(x)
    x = x[order]
    p = p[order]

    loss = x < 0
    gain = ~loss
    total = 0.0
    if loss.any():
        xl = x[loss]
        pl = p[loss]
        cum = np.cumsum(pl)
        prev = np.r_[0.0, cum[:-1]]
        dw = _weight_prelec_like(cum, pars.gamma_loss) - _weight_prelec_like(prev, pars.gamma_loss)
        val = -pars.loss_aversion * (-xl) ** pars.alpha_loss
        total += float(np.dot(dw, val))
    if gain.any():
        xg = x[gain]
        pg = p[gain]
        surv = np.cumsum(pg[::-1])[::-1]
        next_surv = np.r_[surv[1:], 0.0]
        dw = _weight_prelec_like(surv, pars.gamma_gain) - _weight_prelec_like(next_surv, pars.gamma_gain)
        val = xg ** pars.alpha_gain
        total += float(np.dot(dw, val))
    return total


def optimize_cpt(scenarios: np.ndarray, pars: CPTParams,
                 max_weight: float = 0.40, n_starts: int = 12,
                 seed: int = 1234) -> Tuple[np.ndarray, float]:
    """Long-only, fully invested CPT portfolio optimization."""
    X = np.asarray(scenarios, float)
    n_assets = X.shape[1]
    max_weight = max(max_weight, 1.0 / n_assets + 1e-5)
    bounds = [(0.0, max_weight)] * n_assets
    cons = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)

    def obj(w):
        return -cpt_value(X @ w, pars=pars)

    rng = np.random.default_rng(seed)
    starts = [np.full(n_assets, 1.0 / n_assets)]
    for _ in range(max(0, n_starts - 1)):
        z = rng.dirichlet(np.ones(n_assets))
        # project softly to cap by mixing with equal weight until feasible
        if z.max() > max_weight:
            lo, hi = 0.0, 1.0
            eq = np.full(n_assets, 1.0 / n_assets)
            for _ in range(40):
                a = 0.5 * (lo + hi)
                zz = a * z + (1 - a) * eq
                if zz.max() <= max_weight:
                    lo = a
                else:
                    hi = a
            z = lo * z + (1 - lo) * eq
        starts.append(z)

    best = None
    for x0 in starts:
        res = optimize.minimize(obj, x0, method="SLSQP", bounds=bounds,
                                constraints=cons,
                                options={"maxiter": 600, "ftol": 1e-10, "disp": False})
        if res.success and np.isfinite(res.fun):
            if best is None or res.fun < best.fun:
                best = res
    if best is None:
        # transparent fallback rather than silent solver failure
        w = np.full(n_assets, 1.0 / n_assets)
        return w, -obj(w)
    return np.asarray(best.x), -float(best.fun)


def near_pd_corr(R: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    A = (np.asarray(R, float) + np.asarray(R, float).T) / 2.0
    val, vec = np.linalg.eigh(A)
    val = np.maximum(val, floor)
    B = (vec * val) @ vec.T
    d = np.sqrt(np.maximum(np.diag(B), floor))
    C = B / np.outer(d, d)
    np.fill_diagonal(C, 1.0)
    return C


def empirical_u(hist: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Out-of-sample empirical CDF transform using only historical data."""
    hist = np.asarray(hist, float)
    x = np.asarray(x, float)
    out = np.empty_like(x, float)
    for j in range(hist.shape[1]):
        h = np.sort(hist[:, j])
        ranks = np.searchsorted(h, x[:, j], side="right")
        out[:, j] = (ranks + 0.5) / (len(h) + 1.0)
    return np.clip(out, 1e-6, 1 - 1e-6)


def hist_pseudo_u(hist: np.ndarray) -> np.ndarray:
    out = np.empty_like(hist, float)
    for j in range(hist.shape[1]):
        out[:, j] = stats.rankdata(hist[:, j], method="average") / (hist.shape[0] + 1.0)
    return np.clip(out, 1e-6, 1 - 1e-6)


def gaussian_copula_logpdf(U: np.ndarray, R: np.ndarray) -> np.ndarray:
    Z = stats.norm.ppf(np.clip(U, EPS, 1 - EPS))
    R = near_pd_corr(R)
    sign, logdet = np.linalg.slogdet(R)
    invR = np.linalg.inv(R)
    q = np.einsum("ij,jk,ik->i", Z, invR - np.eye(R.shape[0]), Z)
    return -0.5 * logdet - 0.5 * q


def t_copula_logpdf(U: np.ndarray, R: np.ndarray, nu: float) -> np.ndarray:
    U = np.clip(U, EPS, 1 - EPS)
    X = stats.t.ppf(U, df=nu)
    d = X.shape[1]
    R = near_pd_corr(R)
    sign, logdet = np.linalg.slogdet(R)
    invR = np.linalg.inv(R)
    quad = np.einsum("ij,jk,ik->i", X, invR, X)
    log_multi = (gammaln((nu + d) / 2) - gammaln(nu / 2)
                 - 0.5 * logdet - d / 2 * np.log(nu * np.pi)
                 - (nu + d) / 2 * np.log1p(quad / nu))
    log_uni = np.sum(stats.t.logpdf(X, df=nu), axis=1)
    return log_multi - log_uni


def kendall_corr(U: np.ndarray) -> np.ndarray:
    d = U.shape[1]
    R = np.eye(d)
    for i in range(d):
        for j in range(i + 1, d):
            tau = stats.kendalltau(U[:, i], U[:, j], nan_policy="omit").statistic
            rho = np.sin(np.pi * float(tau) / 2.0) if np.isfinite(tau) else 0.0
            R[i, j] = R[j, i] = rho
    return near_pd_corr(R)


def fit_static_t(U: np.ndarray, nu_grid: Iterable[float]) -> Tuple[np.ndarray, float]:
    R = kendall_corr(U)
    best = (-np.inf, None)
    for nu in nu_grid:
        ll = float(np.sum(t_copula_logpdf(U, R, nu)))
        if ll > best[0]:
            best = (ll, float(nu))
    return R, best[1]


def dcc_path(U: np.ndarray, dist: str, Rbar: np.ndarray, a: float, b: float,
             shrink: float = 0.02, nu: float = 8.0) -> List[np.ndarray]:
    if dist == "gaussian":
        Z = stats.norm.ppf(np.clip(U, EPS, 1 - EPS))
    elif dist == "t":
        Z = stats.t.ppf(np.clip(U, EPS, 1 - EPS), df=nu)
        Z *= math.sqrt((nu - 2.0) / nu)  # unit variance
    else:
        raise ValueError(dist)
    Q = np.array(Rbar, copy=True)
    path = []
    I = np.eye(Rbar.shape[0])
    for t in range(len(Z)):
        if t > 0:
            zz = np.outer(Z[t - 1], Z[t - 1])
            Q = (1.0 - a - b) * Rbar + a * zz + b * Q
        d = np.sqrt(np.maximum(np.diag(Q), EPS))
        R = Q / np.outer(d, d)
        R = (1 - shrink) * R + shrink * I
        path.append(near_pd_corr(R))
    return path


def tune_dcc(U_train: np.ndarray, U_val: np.ndarray, dist: str,
             nu: float = 8.0) -> Tuple[float, float, float]:
    Rbar = kendall_corr(U_train)
    combined = np.vstack([U_train, U_val])
    ntr = len(U_train)
    best = (-np.inf, None)
    for a in (0.01, 0.025, 0.05, 0.08):
        for b in (0.85, 0.90, 0.94, 0.97):
            if a + b >= 0.995:
                continue
            for shrink in (0.01, 0.03, 0.07):
                path = dcc_path(combined, dist, Rbar, a, b, shrink, nu)
                vals = []
                for k in range(ntr, len(combined)):
                    R = path[k]
                    if dist == "gaussian":
                        vals.append(gaussian_copula_logpdf(combined[k:k+1], R)[0])
                    else:
                        vals.append(t_copula_logpdf(combined[k:k+1], R, nu)[0])
                score = float(np.mean(vals))
                if score > best[0]:
                    best = (score, (a, b, shrink))
    return best[1]


def clayton_logpdf(U: np.ndarray, theta: float, survival: bool = False) -> np.ndarray:
    """Exchangeable d-dimensional Clayton / survival-Clayton copula density."""
    U = np.clip(np.asarray(U, float), 1e-10, 1-1e-10)
    if survival:
        U = 1.0 - U
    d = U.shape[1]
    th = max(float(theta), 1e-6)
    S = np.sum(U ** (-th), axis=1) - d + 1.0
    coeff = sum(np.log1p(k * th) for k in range(1, d))
    return coeff - (1.0 + th) * np.sum(np.log(U), axis=1) - (d + 1.0 / th) * np.log(S)


def fit_clayton(U: np.ndarray, survival: bool = False) -> float:
    def obj(logth):
        th = float(np.exp(logth[0]))
        return -float(np.sum(clayton_logpdf(U, th, survival=survival)))
    res = optimize.minimize(obj, np.array([np.log(0.8)]), method="L-BFGS-B",
                            bounds=[(np.log(1e-3), np.log(30.0))])
    return float(np.exp(res.x[0])) if res.success else 0.8


def draw_clayton(n: int, d: int, theta: float, rng: np.random.Generator,
                  survival: bool = False) -> np.ndarray:
    th = max(float(theta), 1e-6)
    if th < 1e-4:
        U = rng.random((n, d))
    else:
        V = rng.gamma(shape=1.0/th, scale=1.0, size=n)
        E = rng.exponential(scale=1.0, size=(n, d))
        U = (1.0 + E / V[:, None]) ** (-1.0/th)
    return 1.0-U if survival else U


def average_tail_dependence(model: str, R: np.ndarray, param: float) -> Tuple[float, float]:
    """Mean pairwise lower/upper tail-dependence coefficients for reporting."""
    if model in {"static_gaussian", "dynamic_gaussian"}:
        return 0.0, 0.0
    if model == "static_clayton_lower":
        return float(2.0 ** (-1.0 / max(param, 1e-8))), 0.0
    if model == "static_clayton_upper":
        return 0.0, float(2.0 ** (-1.0 / max(param, 1e-8)))
    # Student-t copula: pair-specific symmetric tail dependence, summarized by mean.
    nu = float(param)
    vals = []
    for i in range(R.shape[0]):
        for j in range(i+1, R.shape[0]):
            rho = float(np.clip(R[i,j], -0.999, 0.999))
            arg = -math.sqrt((nu+1.0)*(1.0-rho)/(1.0+rho))
            vals.append(2.0 * stats.t.cdf(arg, df=nu+1.0))
    v = float(np.mean(vals)) if vals else 0.0
    return v, v


def draw_copula(model: str, n: int, R: np.ndarray, rng: np.random.Generator,
                nu: float = 8.0) -> np.ndarray:
    d = R.shape[0]
    if model == "static_clayton_lower":
        return draw_clayton(n, d, nu, rng, survival=False)
    if model == "static_clayton_upper":
        return draw_clayton(n, d, nu, rng, survival=True)
    if model.endswith("gaussian"):
        z = rng.multivariate_normal(np.zeros(d), R, size=n)
        return stats.norm.cdf(z)
    z = rng.multivariate_normal(np.zeros(d), R, size=n)
    s = rng.chisquare(nu, size=n) / nu
    x = z / np.sqrt(s)[:, None]
    return stats.t.cdf(x, df=nu)


def inverse_empirical(hist: np.ndarray, U: np.ndarray) -> np.ndarray:
    out = np.empty_like(U)
    for j in range(hist.shape[1]):
        out[:, j] = np.quantile(hist[:, j], U[:, j], method="linear")
    return out


def transformed_sides(x: np.ndarray, pars: CPTParams) -> Tuple[np.ndarray, np.ndarray]:
    z = np.asarray(x, float) - pars.reference
    gain = np.maximum(z, 0.0) ** pars.alpha_gain
    loss = pars.loss_aversion * np.maximum(-z, 0.0) ** pars.alpha_loss
    return gain, loss


def _distorted_survival_integral(a: np.ndarray, b: np.ndarray, gamma: float) -> float:
    """Exact step-function integral of |w(S_a)-w(S_b)| for empirical samples."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    knots = np.unique(np.r_[0.0, a[a > 0], b[b > 0]])
    if knots.size <= 1:
        return 0.0
    # survival is constant on [k_i,k_{i+1}); evaluate just to right of k_i
    total = 0.0
    for lo, hi in zip(knots[:-1], knots[1:]):
        mid = lo + 0.5 * (hi - lo)
        sa = np.mean(a > mid)
        sb = np.mean(b > mid)
        total += (hi - lo) * abs(float(_weight_prelec_like(np.array([sa]), gamma)[0])
                                 - float(_weight_prelec_like(np.array([sb]), gamma)[0]))
    return float(total)


def behavioral_survival_discrepancy(forecast: np.ndarray, realized: np.ndarray,
                                    pars: CPTParams) -> float:
    fg, fl = transformed_sides(forecast, pars)
    rg, rl = transformed_sides(realized, pars)
    return (_distorted_survival_integral(fg, rg, pars.gamma_gain)
            + _distorted_survival_integral(fl, rl, pars.gamma_loss))


def max_drawdown(r: np.ndarray) -> float:
    wealth = np.cumprod(1.0 + np.asarray(r, float))
    peak = np.maximum.accumulate(wealth)
    return float(np.min(wealth / peak - 1.0))


def load_panel(path: Path, input_kind: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    date_col = next((c for c in df.columns if c.lower() in {"date", "datetime", "time"}), df.columns[0])
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).drop_duplicates(date_col).set_index(date_col)
    num = df.select_dtypes(include=[np.number]).copy()
    # strip common prefixes if present
    num.columns = [str(c).replace("return_", "").replace("ret_", "") for c in num.columns]
    if input_kind == "prices":
        out = np.log(num).diff().dropna()
    else:
        out = num.dropna(how="any")
    out = out.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if out.shape[1] < 2:
        raise ValueError("Need at least two numeric asset columns.")
    return out


def annualized_metrics(daily: np.ndarray) -> Dict[str, float]:
    r = np.asarray(daily, float)
    mu = float(np.mean(r) * 252)
    vol = float(np.std(r, ddof=1) * math.sqrt(252)) if len(r) > 1 else np.nan
    return {"ann_mean": mu, "ann_vol": vol, "sharpe": mu / vol if vol > 0 else np.nan,
            "max_drawdown": max_drawdown(r)}


def run(args):
    inp = Path(args.input)
    outdir = Path(args.output)
    outdir.mkdir(parents=True, exist_ok=True)
    Rets = load_panel(inp, args.input_kind)
    if args.assets:
        requested = [x.strip() for x in args.assets.split(",") if x.strip()]
        keep = [x for x in requested if x in Rets.columns]
        if len(keep) >= 2:
            Rets = Rets[keep]

    n = len(Rets)
    if args.train + args.validation + args.min_test > n:
        raise ValueError(f"Not enough observations ({n}) for requested chronology.")
    train_end = args.train
    val_end = args.train + args.validation
    train = Rets.iloc[:train_end].to_numpy()
    val = Rets.iloc[train_end:val_end].to_numpy()
    test = Rets.iloc[val_end:].copy()

    Utr = hist_pseudo_u(train)
    Uv = empirical_u(train, val)
    Rg = kendall_corr(Utr)
    Rt, nu = fit_static_t(Utr, args.nu_grid)
    # Tune DCC once on training/validation only.
    dcc_g = tune_dcc(Utr, Uv, "gaussian")
    # For t, also validate nu choices jointly (coarse but frozen before test)
    best_t = (-np.inf, None)
    combined = np.vstack([Utr, Uv])
    for nu0 in args.nu_grid:
        try:
            abc = tune_dcc(Utr, Uv, "t", nu=float(nu0))
            path = dcc_path(combined, "t", Rt, *abc, nu=float(nu0))
            vals = [t_copula_logpdf(combined[k:k+1], path[k], float(nu0))[0]
                    for k in range(len(Utr), len(combined))]
            sc = float(np.mean(vals))
            if sc > best_t[0]:
                best_t = (sc, (float(nu0), abc))
        except Exception:
            pass
    if best_t[1] is not None:
        nu_dyn, dcc_t = best_t[1]
    else:
        nu_dyn, dcc_t = nu, (0.03, 0.94, 0.03)

    pars = preference_params(args.preference_regime, args.reference)
    rng = np.random.default_rng(args.seed)
    models = ["static_gaussian", "static_t", "dynamic_gaussian", "dynamic_t",
              "static_clayton_lower", "static_clayton_upper"]
    rows = []
    weight_rows = []
    prev_w = {m: np.full(Rets.shape[1], 1 / Rets.shape[1]) for m in models}
    daily_net = {m: [] for m in models}

    # sequential test in non-overlapping holding blocks
    for block_start in range(0, len(test), args.holding):
        block = test.iloc[block_start:block_start + args.holding]
        if len(block) < max(5, args.holding // 2):
            break
        global_pos = val_end + block_start
        hist_df = Rets.iloc[max(0, global_pos - args.lookback):global_pos]
        hist = hist_df.to_numpy()
        Uh = hist_pseudo_u(hist)
        Ublock = empirical_u(hist, block.to_numpy())

        R_static = kendall_corr(Uh)
        R_t_static, nu_static = fit_static_t(Uh, args.nu_grid)
        theta_cl_lower = fit_clayton(Uh, survival=False)
        theta_cl_upper = fit_clayton(Uh, survival=True)
        # Build dynamic states from rolling history; validation-tuned dynamics are frozen.
        path_g = dcc_path(Uh, "gaussian", R_static, *dcc_g, nu=8.0)
        path_t = dcc_path(Uh, "t", R_t_static, *dcc_t, nu=nu_dyn)
        R_dyn_g = path_g[-1]
        R_dyn_t = path_t[-1]

        specs = {
            "static_gaussian": (R_static, 8.0),
            "static_t": (R_t_static, nu_static),
            "dynamic_gaussian": (R_dyn_g, 8.0),
            "dynamic_t": (R_dyn_t, nu_dyn),
            "static_clayton_lower": (np.eye(R_static.shape[0]), theta_cl_lower),
            "static_clayton_upper": (np.eye(R_static.shape[0]), theta_cl_upper),
        }

        # Ex-post oracle for decision-regret evaluation; never used to form a trading decision.
        oracle_w, oracle_val = optimize_cpt(block.to_numpy(), pars, args.max_weight,
                                            n_starts=args.n_starts, seed=args.seed + block_start + 999)
        bagged_w = None
        bagged_val = np.nan
        if args.oracle_bootstrap_reps > 0:
            bw = []
            brng = np.random.default_rng(args.seed + block_start + 7001)
            Xb = block.to_numpy()
            for rr in range(args.oracle_bootstrap_reps):
                idx = brng.integers(0, len(Xb), size=len(Xb))
                wb, _ = optimize_cpt(Xb[idx], pars, args.max_weight,
                                     n_starts=max(4, args.n_starts//2),
                                     seed=args.seed + block_start + 8000 + rr)
                bw.append(wb)
            bagged_w = np.mean(np.asarray(bw), axis=0)
            bagged_w = np.clip(bagged_w, 0, args.max_weight)
            bagged_w = bagged_w / bagged_w.sum()
            bagged_val = cpt_value(Xb @ bagged_w, pars=pars)

        for mi, model in enumerate(models):
            Rm, num = specs[model]
            Usc = draw_copula(model, args.scenarios, Rm, rng, num)
            scen = inverse_empirical(hist, Usc)
            w, exante = optimize_cpt(scen, pars, args.max_weight, args.n_starts,
                                     args.seed + 37 * block_start + mi)
            realized = block.to_numpy() @ w
            realized_cpt = cpt_value(realized, pars=pars)
            regret = max(0.0, oracle_val - realized_cpt)
            forecast_payoff = scen @ w
            disc = behavioral_survival_discrepancy(forecast_payoff, realized, pars)
            lin_delta, influence_score = cpt_influence_approximation(forecast_payoff, realized, pars)
            if model == "static_gaussian":
                logscore = float(np.mean(gaussian_copula_logpdf(Ublock, Rm)))
            elif model == "dynamic_gaussian":
                # score with the state fixed at the rebalance date; forecast interpretation
                logscore = float(np.mean(gaussian_copula_logpdf(Ublock, Rm)))
            elif model in {"static_clayton_lower", "static_clayton_upper"}:
                logscore = float(np.mean(clayton_logpdf(Ublock, num, survival=model.endswith("upper"))))
            else:
                logscore = float(np.mean(t_copula_logpdf(Ublock, Rm, num)))

            lamL, lamU = average_tail_dependence(model, Rm, num)
            turnover = float(np.sum(np.abs(w - prev_w[model])))
            net = realized.copy()
            net[0] -= args.cost * turnover
            daily_net[model].extend(net.tolist())
            prev_w[model] = w
            rows.append({
                "block_start": str(block.index[0].date()),
                "block_end": str(block.index[-1].date()),
                "model": model,
                "logscore": logscore,
                "exante_cpt": exante,
                "realized_cpt": realized_cpt,
                "oracle_cpt": oracle_val,
                "cpt_regret": regret,
                "behavioral_survival_discrepancy": disc,
                "cpt_influence_linearized_delta": lin_delta,
                "cpt_influence_score": influence_score,
                "turnover": turnover,
                "mean_pairwise_lambda_L": lamL,
                "mean_pairwise_lambda_U": lamU,
                "preference_regime": args.preference_regime,
                "bagged_benchmark_cpt": bagged_val,
                "bagged_benchmark_gap": (bagged_val - realized_cpt) if np.isfinite(bagged_val) else np.nan,
            })
            wr = {"date": str(block.index[0].date()), "model": model}
            wr.update({a: float(v) for a, v in zip(Rets.columns, w)})
            weight_rows.append(wr)

    blocks = pd.DataFrame(rows)
    weights = pd.DataFrame(weight_rows)
    if blocks.empty:
        raise RuntimeError("No test blocks were produced.")

    blocks.to_csv(outdir / "block_level_results.csv", index=False)
    weights.to_csv(outdir / "portfolio_weights.csv", index=False)

    summary = []
    for model in models:
        b = blocks[blocks.model == model]
        met = annualized_metrics(np.asarray(daily_net[model]))
        summary.append({
            "model": model,
            "mean_logscore": b.logscore.mean(),
            "mean_cpt_regret": b.cpt_regret.mean(),
            "median_cpt_regret": b.cpt_regret.median(),
            "mean_behavioral_discrepancy": b.behavioral_survival_discrepancy.mean(),
            "mean_cpt_influence_score": b.cpt_influence_score.mean(),
            "mean_turnover": b.turnover.mean(),
            "mean_pairwise_lambda_L": b.mean_pairwise_lambda_L.mean(),
            "mean_pairwise_lambda_U": b.mean_pairwise_lambda_U.mean(),
            **met,
        })
    sm = pd.DataFrame(summary)
    sm.to_csv(outdir / "model_summary.csv", index=False)

    # Do statistical and decision criteria identify the same model at block level?
    p = blocks.pivot(index="block_start", columns="model", values=["logscore", "cpt_regret"])
    disagreements = []
    for idx, row in p.iterrows():
        ls = row["logscore"].dropna()
        rg = row["cpt_regret"].dropna()
        if len(ls) and len(rg):
            best_stat = ls.idxmax()
            best_dec = rg.idxmin()
            disagreements.append({"block_start": idx, "logscore_winner": best_stat,
                                  "regret_winner": best_dec, "same_winner": best_stat == best_dec})
    dg = pd.DataFrame(disagreements)
    dg.to_csv(outdir / "criterion_disagreement.csv", index=False)

    # Moving-block bootstrap interval for the disagreement rate.
    disagreement_ci = [None, None]
    if len(dg) >= 4:
        x = (~dg["same_winner"].astype(bool)).astype(float).to_numpy()
        B = max(2, int(round(len(x) ** (1/3))))
        brng = np.random.default_rng(args.seed + 99117)
        vals = []
        for _ in range(args.disagreement_bootstrap_reps):
            draw = []
            while len(draw) < len(x):
                st = int(brng.integers(0, len(x)))
                draw.extend([x[(st+j) % len(x)] for j in range(B)])
            vals.append(float(np.mean(draw[:len(x)])))
        disagreement_ci = [float(np.quantile(vals, .025)), float(np.quantile(vals, .975))]
        pd.DataFrame({"bootstrap_disagreement_rate": vals}).to_csv(outdir / "disagreement_bootstrap.csv", index=False)

    meta = {
        "input": str(inp), "input_kind": args.input_kind,
        "assets": list(Rets.columns), "n_observations": int(n),
        "train": int(args.train), "validation": int(args.validation),
        "test": int(len(test)), "holding_days": int(args.holding),
        "lookback_days": int(args.lookback), "scenarios": int(args.scenarios),
        "one_way_cost": float(args.cost), "max_weight": float(args.max_weight),
        "dynamic_gaussian_tuning": list(map(float, dcc_g)),
        "dynamic_t_nu": float(nu_dyn), "dynamic_t_tuning": list(map(float, dcc_t)),
        "preference_regime": args.preference_regime,
        "oracle_bootstrap_reps": int(args.oracle_bootstrap_reps),
        "decision_statistical_winner_agreement_rate": float(dg.same_winner.mean()) if len(dg) else None,
        "decision_statistical_winner_disagreement_rate": float(1-dg.same_winner.mean()) if len(dg) else None,
        "disagreement_rate_95pct_block_bootstrap_ci": disagreement_ci,
        "note": "The ex-post oracle is used only to measure decision regret, never to form a trading decision."
    }
    (outdir / "run_metadata.json").write_text(json.dumps(meta, indent=2))
    print(sm.to_string(index=False))
    print("\nAgreement rate between log-score winner and CPT-regret winner:", meta["decision_statistical_winner_agreement_rate"])


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--input-kind", choices=["prices", "returns"], default="prices")
    p.add_argument("--output", default="Results/real_market")
    p.add_argument("--assets", default="SPY,QQQ,IWM,EFA,EEM,TLT,IEF,GLD,VNQ,HYG,XLF,XLK")
    p.add_argument("--train", type=int, default=1260)
    p.add_argument("--validation", type=int, default=504)
    p.add_argument("--min-test", type=int, default=500)
    p.add_argument("--lookback", type=int, default=756)
    p.add_argument("--holding", type=int, default=21)
    p.add_argument("--scenarios", type=int, default=2000)
    p.add_argument("--max-weight", type=float, default=0.40)
    p.add_argument("--cost", type=float, default=0.001)
    p.add_argument("--reference", type=float, default=0.0)
    p.add_argument("--preference-regime", choices=["baseline","high_distortion","linear_no_distortion","expected_utility"], default="baseline")
    p.add_argument("--oracle-bootstrap-reps", type=int, default=0)
    p.add_argument("--disagreement-bootstrap-reps", type=int, default=1000)
    p.add_argument("--n-starts", type=int, default=10)
    p.add_argument("--seed", type=int, default=20261125)
    p.add_argument("--nu-grid", type=float, nargs="+", default=[4, 6, 8, 10, 12, 16, 24])
    return p.parse_args()



# ---- Local decision sensitivity tools --------------------------------------
def _weight_derivative_numeric(p: float, gamma: float, h: float = 1e-5) -> float:
    p = float(np.clip(p, 1e-4, 1 - 1e-4))
    lo, hi = max(1e-6, p-h), min(1-1e-6, p+h)
    wlo = float(_weight_prelec_like(np.array([lo]), gamma)[0])
    whi = float(_weight_prelec_like(np.array([hi]), gamma)[0])
    return (whi - wlo) / (hi - lo)


def _linearized_side_error(base: np.ndarray, alt: np.ndarray, gamma: float,
                           clip: float = 0.01) -> Tuple[float, float]:
    base = np.asarray(base, float); alt = np.asarray(alt, float)
    knots = np.unique(np.r_[0.0, base[base > 0], alt[alt > 0]])
    signed = 0.0; absolute = 0.0
    for lo, hi in zip(knots[:-1], knots[1:]):
        mid = lo + 0.5*(hi-lo)
        sb = float(np.mean(base > mid)); sa = float(np.mean(alt > mid))
        der = _weight_derivative_numeric(np.clip(sb, clip, 1-clip), gamma)
        term = (hi-lo)*der*(sa-sb)
        signed += term; absolute += abs(term)
    return float(signed), float(absolute)


def cpt_influence_approximation(base: np.ndarray, alt: np.ndarray,
                                pars: CPTParams, clip: float = 0.01) -> Tuple[float, float]:
    """First-order CPT value perturbation and its absolute influence score.

    The base law determines the CPT influence kernel w'(S). Extreme survival
    probabilities are clipped only for the derivative approximation; the exact
    behavioral-survival discrepancy remains available without this clipping.
    """
    bg, bl = transformed_sides(base, pars)
    ag, al = transformed_sides(alt, pars)
    sg, ag_abs = _linearized_side_error(bg, ag, pars.gamma_gain, clip)
    sl, al_abs = _linearized_side_error(bl, al, pars.gamma_loss, clip)
    return float(sg - sl), float(ag_abs + al_abs)
if __name__ == "__main__":
    run(parse_args())
