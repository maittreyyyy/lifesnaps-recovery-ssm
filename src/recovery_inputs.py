"""Which daytime inputs drive next morning recovery? (Deliverable 3 model refinement)

The D2/D3 recovery model uses two inputs: minutes asleep and steps the day before.
This script compares that model with versions that use training intensity instead:
energy expenditure (calories) and minutes in Fitbit's cardio and peak heart rate zones.

Model (one hidden recovery state x, per person z scores, missing values handled by the Kalman filter):
    x_t = phi * x_{t-1} + b . u_t + w_t,      w_t ~ N(0, q)
    y_t = c * x_t + v_t,                      v_t ~ N(0, diag(r)),  c[hr_nadir] = -1
All models use the same nine night features and the same held out days (last 30% of each person),
so BIC and held out error are directly comparable.

Inputs come from the day BEFORE the night. On days the watch was not worn (steps missing),
intensity is set to missing so that non wear does not look like rest.

Run:
    python src/recovery_inputs.py            # uses data/processed/d3/intensity_inputs.parquet
    python src/recovery_inputs.py --rebuild  # rebuilds that file from data/raw/daily_fitbit_sema_df_unprocessed.csv
Writes results/d3/recovery_inputs.json and results/d3/recovery_inputs_effects.png
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "processed" / "d3"
RAW_DAILY = ROOT / "data" / "raw" / "daily_fitbit_sema_df_unprocessed.csv"
OUT = ROOT / "results" / "d3"; OUT.mkdir(parents=True, exist_ok=True)

OBS = ["hr_nadir", "rmssd_mean", "hr_drop", "deep_frac", "wake_per_h", "temp_mean",
       "nadir_frac", "rmssd_late_minus_early", "deep_first_half"]
INTENSITY = ["calories", "hr_zone_high", "vigorous", "moderate", "exercise"]
EXERCISE = "Run|Bike|Workout|Sport|Aerobic|Swim|Tennis|Hike|Weights|Elliptical|Yoga|Spinning|Interval"
MODELS = [("D3: sleep + steps", ["minutesAsleep", "steps_prev"]),
          ("+ vigorous + HR zone minutes", ["minutesAsleep", "steps_prev", "vigorous", "hr_zone_high"]),
          ("intensity instead of steps", ["minutesAsleep", "vigorous", "moderate", "hr_zone_high", "exercise"]),
          ("sleep + calories + HR zone minutes", ["minutesAsleep", "calories", "hr_zone_high"])]
CHOSEN = "sleep + calories + HR zone minutes"
TEST_FRAC, Z_CLIP, LOG2PI = 0.3, 4, np.log(2 * np.pi)


def build_intensity():
    raw = pd.read_csv(RAW_DAILY, low_memory=False)
    raw["date"] = pd.to_datetime(raw.date); raw["id"] = raw.id.astype(str)
    raw = raw.drop_duplicates(["id", "date"]); worn = raw.steps.notna()
    X = pd.DataFrame({"id": raw.id, "date": raw.date + pd.Timedelta(days=1)})      # day before the night
    X["vigorous"] = np.log1p(raw.very_active_minutes.where(worn))
    X["moderate"] = np.log1p(raw.moderately_active_minutes.where(worn))
    X["hr_zone_high"] = np.log1p((raw.minutes_in_default_zone_2 + raw.minutes_in_default_zone_3).where(worn))
    X["exercise"] = raw.activityType.fillna("").str.contains(EXERCISE, regex=True).astype(float).where(worn)
    X["calories"] = raw.calories.where(worn)
    X.to_parquet(D / "intensity_inputs.parquet")
    return X


def load(rebuild):
    d = pd.read_parquet(D / "daily_states.parquet"); d["date"] = pd.to_datetime(d.date)
    X = build_intensity() if rebuild or not (D / "intensity_inputs.parquet").exists() else pd.read_parquet(D / "intensity_inputs.parquet")
    d = d.merge(X, on=["id", "date"], how="left")
    g = d.groupby("id")[INTENSITY]
    d[INTENSITY] = ((d[INTENSITY] - g.transform("mean")) / g.transform("std")).clip(-Z_CLIP, Z_CLIP)
    d = d.sort_values(["id", "date"]).reset_index(drop=True)
    d["test"] = d.groupby("id").date.rank(pct=True) > 1 - TEST_FRAC
    return d


def arrays(d, inputs):
    ids = d.id.unique(); T = d.groupby("id").size().max(); K = len(OBS)
    Y = np.full((len(ids), T, K), np.nan); U = np.zeros((len(ids), T, len(inputs)))
    te = np.zeros((len(ids), T), bool); pid = np.empty((len(ids), T), object)
    for i, (p, g) in enumerate(d.groupby("id", sort=False)):
        n = len(g); Y[i, :n] = g[OBS].to_numpy(); U[i, :n] = g[inputs].fillna(0).to_numpy()
        te[i, :n] = g.test.to_numpy(); pid[i, :n] = p
    Yfit = Y.copy(); Yfit[te] = np.nan
    return Y, Yfit, U, te, pid


def unpack(th, nU):
    K = len(OBS); phi = np.tanh(th[0]); b = th[1:1 + nU]; i = 1 + nU
    c = np.r_[-1.0, th[i:i + K - 1]]; i += K - 1
    return phi, b, c, np.exp(th[i]), 0.05 + np.exp(th[i + 1:i + 1 + K])


def kalman(th, U, Y):
    """Scalar state Kalman filter for all people at once (information form update)."""
    phi, b, c, q, rn = unpack(th, U.shape[2]); N = Y.shape[0]
    m, P, ll = np.zeros(N), np.ones(N), 0.0; pred = np.full_like(Y, np.nan); xs = np.full(Y.shape[:2], np.nan)
    for t in range(Y.shape[1]):
        m = phi * m + U[:, t] @ b; P = phi ** 2 * P + q
        y = Y[:, t]; ok = np.isfinite(y); pred[:, t] = m[:, None] * c[None]
        Ri = np.where(ok, 1 / rn, 0); ym = np.where(ok, y, 0)
        prec = 1 / P + (Ri * c ** 2).sum(1)
        v = ym - m[:, None] * c[None]; wc = Ri * c
        quad = (Ri * v * v).sum(1) - (wc * v).sum(1) ** 2 / prec
        ll += -0.5 * (ok.sum() * LOG2PI + (np.log(np.where(ok, rn, 1)).sum(1) + np.log(P * prec)).sum() + quad.sum())
        m = (m / P + (Ri * c * ym).sum(1)) / prec          # posterior mean (uses the prior P)
        P = 1 / prec                                        # posterior variance
        xs[:, t] = m
    return ll, pred, xs


def fit(d, name, inputs):
    Y, Yfit, U, te, pid = arrays(d, inputs); K, nU = len(OBS), len(inputs)
    th0 = np.zeros(1 + nU + K - 1 + 1 + K); th0[0] = 0.3
    res = minimize(lambda th: -kalman(th, U, Yfit)[0], th0, method="L-BFGS-B", options={"maxiter": 600})
    _, pred, _ = kalman(res.x, U, Y)
    phi, b, c, q, rn = unpack(res.x, nU); nobs = int(np.isfinite(Yfit).sum())
    row = {"model": name, "inputs": inputs, "params": len(res.x), "BIC": 2 * res.fun + len(res.x) * np.log(nobs),
           "phi": phi, "half_life_days": np.log(.5) / np.log(abs(phi)), "q": q, "effects": dict(zip(inputs, b)),
           "loadings": dict(zip(OBS, c)), "noise": dict(zip(OBS, rn))}
    se = {}
    for j, o in enumerate(OBS[:2]):
        k = te & np.isfinite(Y[..., j]); e = (Y[..., j][k] - pred[..., j][k]) ** 2
        row[f"test_rmse_{o}"] = float(np.sqrt(e.mean())); se[o] = pd.DataFrame({"id": pid[k], "se": e})
    return row, se


def paired_bootstrap(se_new, se_base, B=2000, seed=0):
    """Change in held out mean squared error, resampling people."""
    diff = pd.Series(se_new.se.values - se_base.se.values).groupby(se_base.id.values).agg(["sum", "size"])
    rng = np.random.default_rng(seed); ids = diff.index.to_numpy(); bs = []
    for _ in range(B):
        s = rng.choice(ids, len(ids)); bs.append(diff.loc[s, "sum"].sum() / diff.loc[s, "size"].sum())
    return float(diff["sum"].sum() / diff["size"].sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--rebuild", action="store_true"); a = ap.parse_args()
    d = load(a.rebuild)
    print("input coverage on model days:", d[INTENSITY].notna().mean().round(2).to_dict())
    rows, ses = [], {}
    for name, inputs in MODELS:
        r, s = fit(d, name, inputs); rows.append(r); ses[name] = s
        print(f"{name:38s} BIC {r['BIC']:9.1f}  phi {r['phi']:.3f}  q {r['q']:.3f}  HR floor RMSE {r['test_rmse_hr_nadir']:.4f}  "
              f"effects {({k: round(v, 3) for k, v in r['effects'].items()})}")
    base = ses[MODELS[0][0]]["hr_nadir"]
    for r in rows[1:]:
        r["hr_floor_mse_change_vs_D3"] = paired_bootstrap(ses[r["model"]]["hr_nadir"], base)
        print(f"{r['model']:38s} change in HR floor test MSE vs D3: {r['hr_floor_mse_change_vs_D3'][0]:+.4f} "
              f"[{r['hr_floor_mse_change_vs_D3'][1]:+.4f}, {r['hr_floor_mse_change_vs_D3'][2]:+.4f}]")
    json.dump({"chosen": CHOSEN, "models": rows}, open(OUT / "recovery_inputs.json", "w"), indent=1, default=float)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    pick = {r["model"]: r for r in rows}
    labels = {"minutesAsleep": "sleep tonight", "steps_prev": "steps", "calories": "energy spent",
              "hr_zone_high": "minutes in high HR zones"}
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2), sharex=True)
    for a_, name in zip(ax, [MODELS[0][0], CHOSEN]):
        eff = pick[name]["effects"]; ks = list(eff)
        a_.barh([labels.get(k, k) for k in ks], [eff[k] for k in ks], color=["#2F63C8" if eff[k] > 0 else "#C2691E" for k in ks])
        a_.axvline(0, c="k", lw=.6); a_.set_title(f"{name}\nBIC {pick[name]['BIC']:,.0f}", fontsize=10)
        a_.set_xlabel("effect on next morning recovery (SD per SD)")
    fig.tight_layout(); fig.savefig(OUT / "recovery_inputs_effects.png", dpi=160)
