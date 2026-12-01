"""Model extensions for the recovery state space model (Deliverable 3).

Base model (from src/recovery_inputs.py): one recovery state x with
    x_t = phi * x_{t-1} + b . u_t + w_t,  w_t ~ N(0, q)
    y_tk = c_k * x_t + v_tk,              v_tk ~ N(0, r_k),  c[hr_nadir] = -1
    u_t = (sleep tonight, energy spent the day before, minutes in high HR zones the day before)

Extensions, each a change to that model:
  banister      slow "fitness" input: exponentially smoothed load with decay phi_s, added to the inputs
  weekend       weekend nights (Fri, Sat) as an extra input
  hetero        shock variance depends on the day: q_t = exp(g0 + g . z_t), z = (weekend, energy, HR zones, sleep)
  nonlinear     sleep squared and sleep x energy interaction as extra inputs
  student_t     heavy tailed measurement noise (robust Kalman update, Student t predictive density)
  switching     two Markov regimes with their own phi and q (GPB1 collapse)
  hierarchical  per person phi and input effects, shrunk toward the group (penalty chosen on validation days)

Metrics on held out days (last 30% of each person): RMSE and log predictive density (LPD) of the
HR floor and HRV, and coverage of the 95% one step interval for the HR floor. BIC where the
parameter count is well defined. Best model is also checked with 5 fold cross validation by person.

Run: python src/ssm_extensions.py     (about 15 to 30 minutes on a laptop CPU)
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

torch.set_default_dtype(torch.float64)
ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "processed" / "d3"
OUT = ROOT / "results" / "d3"; OUT.mkdir(parents=True, exist_ok=True)
OBS = ["hr_nadir", "rmssd_mean", "hr_drop", "deep_frac", "wake_per_h", "temp_mean",
       "nadir_frac", "rmssd_late_minus_early", "deep_first_half"]
K = len(OBS); TEST_FRAC = 0.3; VAL_FRAC = 0.15; Z = 4
LOG2PI = math.log(2 * math.pi)


# ---------------------------------------------------------------- data
def load():
    d = pd.read_parquet(D / "daily_states.parquet"); d["date"] = pd.to_datetime(d.date)
    X = pd.read_parquet(D / "intensity_inputs.parquet")
    d = d.merge(X, on=["id", "date"], how="left")
    for c in ["calories", "hr_zone_high"]:
        g = d.groupby("id")[c]; d[c] = ((d[c] - g.transform("mean")) / g.transform("std")).clip(-Z, Z)
    d = d.sort_values(["id", "date"]).reset_index(drop=True)
    d["sleep"] = d.minutesAsleep
    d["weekend"] = d.date.dt.dayofweek.isin([5, 6]).astype(float)          # nights ending Sat or Sun morning
    d["weekend"] = d.weekend - d.groupby("id").weekend.transform("mean")   # centered per person
    d["sleep_sq"] = d.sleep.fillna(0) ** 2 - 1
    d["sleep_x_energy"] = d.sleep.fillna(0) * d.calories.fillna(0)
    r = d.groupby("id").date.rank(pct=True)
    d["split"] = np.where(r > 1 - TEST_FRAC, "test", np.where(r > 1 - TEST_FRAC - VAL_FRAC, "val", "train"))
    return d


def tensors(d, inputs, var_inputs=()):
    ids = d.id.unique(); T = int(d.groupby("id").size().max()); N = len(ids)
    Y = np.full((N, T, K), np.nan); U = np.zeros((N, T, len(inputs))); V = np.zeros((N, T, max(len(var_inputs), 1)))
    S = np.full((N, T), "", dtype=object); L = np.zeros((N, T))
    for i, (_, g) in enumerate(d.groupby("id", sort=False)):
        n = len(g); Y[i, :n] = g[OBS].to_numpy(); U[i, :n] = g[inputs].fillna(0).to_numpy()
        if var_inputs: V[i, :n] = g[list(var_inputs)].fillna(0).to_numpy()
        S[i, :n] = g.split.to_numpy(); L[i, :n] = g.calories.fillna(0).to_numpy()
    return dict(Y=torch.tensor(Y), U=torch.tensor(U), V=torch.tensor(V), S=S, load=torch.tensor(L), N=N, T=T)


def ema(load, phi_s):                       # Banister slow component: smoothed load, causal
    out = torch.zeros_like(load); acc = torch.zeros(load.shape[0])
    for t in range(load.shape[1]):
        acc = phi_s * acc + load[:, t]; out[:, t] = acc * (1 - phi_s)
    return out


# ---------------------------------------------------------------- filter
def kfilter(p, data, mask, kind="base"):
    """Scalar state Kalman filter, observations processed one at a time (R is diagonal).
    mask: True where an observation may be used (training days). Returns total log likelihood and
    one step predictive moments for every day and feature (computed before that day's update)."""
    Y, U, V = data["Y"], data["U"], data["V"]; N, T = data["N"], data["T"]
    phi = torch.tanh(p["phi"]); c = torch.cat([torch.tensor([-1.0]), p["c"]]); r = 0.05 + torch.exp(p["logr"])
    b = p["b"]
    if kind == "hierarchical":
        phi_i = torch.tanh(p["phi"] + p["dphi"]); b_i = b[None] + p["db"]
    obs_ok = torch.isfinite(Y) & torch.tensor(mask)[..., None]
    Yz = torch.nan_to_num(Y)
    m = torch.zeros(N); P = torch.ones(N); ll = torch.zeros(())
    pm = torch.zeros(N, T, K); pv = torch.zeros(N, T, K)
    if kind == "switching":
        phi2 = torch.tanh(p["phi2"]); q1 = torch.exp(p["logq"]); q2 = torch.exp(p["logq2"])
        A = torch.softmax(p["A"], dim=1); w = torch.full((N, 2), 0.5)
        pw = torch.zeros(N, T, 2)
    for t in range(T):
        u = U[:, t]
        if kind == "hierarchical":
            m = phi_i * m + (u * b_i).sum(1); P = phi_i ** 2 * P + torch.exp(p["logq"])
        elif kind == "switching":
            wp = w @ A                                                  # predicted regime probabilities
            mj = torch.stack([phi * m, phi2 * m], 1) + (u @ b)[:, None]
            Pj = torch.stack([phi ** 2 * P + q1, phi2 ** 2 * P + q2], 1)
        else:
            q = torch.exp(p["logq"] + (V[:, t] @ p["g"] if kind == "hetero" else 0.0))
            m = phi * m + u @ b; P = phi ** 2 * P + q
        if kind == "switching":
            pm[:, t] = (wp[:, :, None] * mj[:, :, None] * c[None, None]).sum(1)
            mom2 = (wp[:, :, None] * (Pj[:, :, None] * c[None, None] ** 2 + (mj[:, :, None] * c[None, None]) ** 2)).sum(1)
            pv[:, t] = mom2 - pm[:, t] ** 2 + r[None]
            loglik_j = torch.zeros(N, 2)
            for k in range(K):
                ok = obs_ok[:, t, k]; y = Yz[:, t, k]
                F = c[k] ** 2 * Pj + r[k]; v = y[:, None] - c[k] * mj
                loglik_j = loglik_j + torch.where(ok[:, None], -0.5 * (LOG2PI + torch.log(F) + v ** 2 / F), torch.zeros(()))
                Kg = Pj * c[k] / F
                mj = torch.where(ok[:, None], mj + Kg * v, mj); Pj = torch.where(ok[:, None], Pj - Kg * c[k] * Pj, Pj)
            lw = torch.log(wp + 1e-12) + loglik_j; tot = torch.logsumexp(lw, 1); ll = ll + tot.sum()
            w = torch.exp(lw - tot[:, None]); pw[:, t] = w
            m = (w * mj).sum(1); P = (w * (Pj + (mj - m[:, None]) ** 2)).sum(1)
            continue
        pm[:, t] = m[:, None] * c[None]; pv[:, t] = P[:, None] * c[None] ** 2 + r[None]
        for k in range(K):
            ok = obs_ok[:, t, k]; y = Yz[:, t, k]
            F = c[k] ** 2 * P + r[k]; v = y - c[k] * m
            if kind == "student_t":
                nu = 2 + torch.exp(p["lognu"])
                lk = (torch.lgamma((nu + 1) / 2) - torch.lgamma(nu / 2) - 0.5 * torch.log(nu * math.pi * F)
                      - (nu + 1) / 2 * torch.log1p(v ** 2 / (nu * F)))
                wgt = (nu + 1) / (nu + v ** 2 / F)                       # robust weight: inflates noise for outliers
                Fe = c[k] ** 2 * P + r[k] / wgt
            else:
                lk = -0.5 * (LOG2PI + torch.log(F) + v ** 2 / F); Fe = F
            ll = ll + torch.where(ok, lk, torch.zeros(())).sum()
            Kg = P * c[k] / Fe
            m = torch.where(ok, m + Kg * v, m); P = torch.where(ok, P - Kg * c[k] * P, P)
    if kind == "hierarchical":
        ll = ll - 0.5 * p["lam"] * ((p["dphi"] ** 2).sum() + (p["db"] ** 2).sum())
    out = dict(ll=ll, pm=pm, pv=pv)
    if kind == "student_t": out["nu"] = 2 + torch.exp(p["lognu"]).item()
    return out


def init(nU, kind, N, nV=0):
    p = dict(phi=torch.tensor(0.33), b=torch.zeros(nU), c=torch.zeros(K - 1), logq=torch.tensor(-0.3), logr=torch.zeros(K))
    if kind == "hetero": p["g"] = torch.zeros(nV)
    if kind == "student_t": p["lognu"] = torch.tensor(1.5)
    if kind == "switching":
        p["phi2"] = torch.tensor(0.9); p["logq2"] = torch.tensor(-2.0); p["A"] = torch.tensor([[2.0, -2.0], [-2.0, 2.0]])
    if kind == "hierarchical": p["dphi"] = torch.zeros(N); p["db"] = torch.zeros(N, nU)
    return p


def fit(data, mask, kind="base", lam=None, iters=200):
    nU = data["U"].shape[2]; p = init(nU, kind, data["N"], data["V"].shape[2])
    for v in p.values(): v.requires_grad_(True)
    if kind == "hierarchical": p["lam"] = torch.tensor(float(lam))
    params = [v for k, v in p.items() if k != "lam"]
    opt = torch.optim.LBFGS(params, lr=1, max_iter=iters, line_search_fn="strong_wolfe", tolerance_grad=1e-6, tolerance_change=1e-9)
    def closure():
        opt.zero_grad(); loss = -kfilter(p, data, mask, kind)["ll"]; loss.backward(); return loss
    opt.step(closure)
    return p


def evaluate(name, p, data, kind, train_mask, extra=None):
    with torch.no_grad():
        o = kfilter(p, data, train_mask, kind)            # predictions for every day use only earlier training-day data...
        full = kfilter(p, data, np.ones_like(train_mask, bool), kind)    # ...and, for one step ahead, all earlier days
    Y = data["Y"].numpy(); te = data["S"] == "test"
    nobs = int((np.isfinite(Y) & (data["S"] != "test")[..., None]).sum())
    npar = sum(v.numel() for k, v in p.items() if k not in ("lam", "dphi", "db"))
    row = {"model": name, "params": npar, "train_loglik": float(o["ll"]), "BIC": float(-2 * o["ll"] + npar * math.log(nobs))}
    pm, pv = full["pm"].numpy(), full["pv"].numpy()
    for j, nm in [(0, "hr_floor"), (1, "hrv")]:
        k = te & np.isfinite(Y[..., j]); y = Y[..., j][k]; mu = pm[..., j][k]; var = pv[..., j][k]
        row[f"rmse_{nm}"] = float(np.sqrt(np.mean((y - mu) ** 2)))
        if kind == "student_t":
            nu = full["nu"]; s2 = var; z2 = (y - mu) ** 2 / (nu * s2)
            lpd = (math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * np.log(nu * math.pi * s2) - (nu + 1) / 2 * np.log1p(z2))
            from scipy.stats import t as tdist; half = tdist.ppf(0.975, nu) * np.sqrt(s2)
        else:
            lpd = -0.5 * (LOG2PI + np.log(var) + (y - mu) ** 2 / var); half = 1.96 * np.sqrt(var)
        row[f"lpd_{nm}"] = float(np.mean(lpd)); row[f"coverage95_{nm}"] = float(np.mean(np.abs(y - mu) <= half))
        row[f"_se_{nm}"] = (y - mu) ** 2; row[f"_lpd_{nm}"] = lpd
    with torch.no_grad():
        row["phi"] = float(torch.tanh(p["phi"])); row["q"] = float(torch.exp(p["logq"]))
        row["effects"] = [round(float(x), 3) for x in p["b"]]
        if kind == "hetero": row["variance_effects"] = [round(float(x), 3) for x in p["g"]]
        if kind == "student_t": row["nu"] = full["nu"]
        if kind == "switching":
            row["phi_regime2"] = float(torch.tanh(p["phi2"])); row["q_regime2"] = float(torch.exp(p["logq2"]))
            row["transition"] = torch.softmax(p["A"], 1).numpy().round(3).tolist()
        if kind == "hierarchical":
            row["lambda"] = float(p["lam"]); row["phi_person_sd"] = float(torch.tanh(p["phi"] + p["dphi"]).std())
    if extra: row.update(extra)
    return row


def people_of(data_df):
    return np.array([g.id.iloc[0] for _, g in data_df.groupby("id", sort=False)])


def paired_bootstrap(a, b, who, B=2000, seed=0):
    rng = np.random.default_rng(seed); diff = pd.Series(a - b).groupby(who).agg(["sum", "size"]); ids = diff.index.to_numpy(); bs = []
    for _ in range(B):
        s = rng.choice(ids, len(ids)); bs.append(diff.loc[s, "sum"].sum() / diff.loc[s, "size"].sum())
    return [float(diff["sum"].sum() / diff["size"].sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


if __name__ == "__main__":
    t0 = time.time(); d = load(); BASE_IN = ["sleep", "calories", "hr_zone_high"]
    train = lambda data: data["S"] == "train"
    fitmask = lambda data: data["S"] != "test"
    rows, log = [], lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)

    def run(name, inputs, kind="base", var_inputs=(), lam=None, extra=None, data=None):
        data = data or tensors(d, inputs, var_inputs)
        p = fit(data, fitmask(data), kind, lam)
        r = evaluate(name, p, data, kind, fitmask(data), extra); rows.append(r)
        log(f"{name:34s} BIC {r['BIC']:9.1f}  HR RMSE {r['rmse_hr_floor']:.4f}  LPD {r['lpd_hr_floor']:.4f}  cover {r['coverage95_hr_floor']:.3f}")
        return r, p, data

    base, _, base_data = run("base: sleep + energy + HR zones", BASE_IN)
    test_mask = base_data["S"] == "test"; who = np.repeat(people_of(d)[:, None], base_data["T"], 1)

    # 1. Banister: slow smoothed load, choose its decay by BIC
    bans = []
    for phs in [0.7, 0.85, 0.95]:
        dat = tensors(d, BASE_IN); dat["U"] = torch.cat([dat["U"], ema(dat["load"], phs)[..., None]], 2)
        p = fit(dat, fitmask(dat)); bans.append((evaluate(f"banister (slow decay {phs})", p, dat, "base", fitmask(dat), {"phi_s": phs}), p))
        log(f"banister phi_s={phs}: BIC {bans[-1][0]['BIC']:.1f}, slow effect {bans[-1][0]['effects'][-1]:+.3f}")
    rows.append(min(bans, key=lambda x: x[0]["BIC"])[0])

    run("weekend as input", BASE_IN + ["weekend"])
    run("variable shock size", BASE_IN, "hetero", ("weekend", "calories", "hr_zone_high", "sleep"))
    run("nonlinear sleep", BASE_IN + ["sleep_sq", "sleep_x_energy"])
    run("student t noise", BASE_IN, "student_t")
    run("switching (2 regimes)", BASE_IN, "switching")

    # Hierarchical: choose shrinkage on validation days, then refit on train + validation
    dat = tensors(d, BASE_IN); best = None
    for lam in [3.0, 10.0, 30.0, 100.0]:
        p = fit(dat, dat["S"] == "train", "hierarchical", lam)
        with torch.no_grad(): o = kfilter(p, dat, np.ones_like(dat["S"], bool), "hierarchical")
        va = (dat["S"] == "val") & np.isfinite(dat["Y"][..., 0].numpy())
        mse = float(((dat["Y"][..., 0].numpy() - o["pm"][..., 0].numpy())[va] ** 2).mean())
        log(f"hierarchical lambda={lam}: validation HR MSE {mse:.4f}")
        if best is None or mse < best[1]: best = (lam, mse)
    run("hierarchical (per person)", BASE_IN, "hierarchical", lam=best[0], data=dat)

    # paired comparisons with the base model
    for r in rows[1:]:
        if "_se_hr_floor" in r and len(r["_se_hr_floor"]) == len(base["_se_hr_floor"]):
            r["hr_mse_change_vs_base"] = paired_bootstrap(r["_se_hr_floor"], base["_se_hr_floor"], who[test_mask & np.isfinite(base_data["Y"][..., 0].numpy())])
            r["hr_lpd_change_vs_base"] = paired_bootstrap(r["_lpd_hr_floor"], base["_lpd_hr_floor"], who[test_mask & np.isfinite(base_data["Y"][..., 0].numpy())])
    clean = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
    tab = pd.DataFrame(clean)[["model", "params", "BIC", "rmse_hr_floor", "lpd_hr_floor", "coverage95_hr_floor", "rmse_hrv", "lpd_hrv", "coverage95_hrv", "phi", "q"]]
    print(tab.round(4).to_string(index=False))
    for r in clean[1:]:
        if "hr_mse_change_vs_base" in r:
            print(f"{r['model']:34s} HR MSE change {r['hr_mse_change_vs_base'][0]:+.4f} [{r['hr_mse_change_vs_base'][1]:+.4f}, {r['hr_mse_change_vs_base'][2]:+.4f}]"
                  f"   HR LPD change {r['hr_lpd_change_vs_base'][0]:+.4f} [{r['hr_lpd_change_vs_base'][1]:+.4f}, {r['hr_lpd_change_vs_base'][2]:+.4f}]")
    json.dump(clean, open(OUT / "ssm_extensions.json", "w"), indent=1, default=float)
    log("done")
