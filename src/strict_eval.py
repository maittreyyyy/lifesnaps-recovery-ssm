"""Strict held out comparison for Deliverable 3: every per person standardization uses training days only.

Re-standardizing a z score with the mean and SD of the person's training days gives exactly the
training only z score, so this needs no raw data. Daytime load inputs come from Cell G with
training only resting and maximum heart rate (day_load_train_ref.parquet) when available.
Run: python src/strict_eval.py [path to day_load parquet]
"""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, "src")
import recovery_inputs as ri

load_path = sys.argv[1] if len(sys.argv) > 1 else "data/processed/d3/day_load_train_ref.parquet"
d = pd.read_parquet(ri.D / "daily_states.parquet"); d["date"] = pd.to_datetime(d.date)
L = pd.read_parquet(load_path); L["date"] = pd.to_datetime(L.date); L["trimp_log"] = np.log1p(L.trimp)
X = pd.read_parquet(ri.D / "intensity_inputs.parquet")
d = d.merge(L[["id", "date", "trimp_log", "evening_hr"]], on=["id", "date"], how="left").merge(X, on=["id", "date"], how="left")
d = d.sort_values(["id", "date"]).reset_index(drop=True)
d["test"] = d.groupby("id").date.rank(pct=True) > 1 - ri.TEST_FRAC
COLS = ri.OBS + ["minutesAsleep", "steps_prev", "calories", "hr_zone_high", "trimp_log", "evening_hr"]
tr = d[~d.test].groupby("id")[COLS]
mu, sd = d.id.map(lambda i: None), None
mean_tr, sd_tr = tr.mean(), tr.std()
for c in COLS:
    d[c] = ((d[c] - d.id.map(mean_tr[c])) / d.id.map(sd_tr[c])).clip(-ri.Z_CLIP, ri.Z_CLIP)

runs = [("D2/D3: sleep + steps", ["minutesAsleep", "steps_prev"]),
        ("sleep + energy + HR zones", ["minutesAsleep", "calories", "hr_zone_high"]),
        ("sleep + TRIMP + evening HR", ["minutesAsleep", "trimp_log", "evening_hr"])]
rows, ses = [], {}
for n, c in runs:
    r, s = ri.fit(d, n, c); rows.append(r); ses[n] = s
y = {o: d.loc[d.test, o].dropna() for o in ri.OBS[:2]}
usual = {o: float(np.sqrt((v ** 2).mean())) for o, v in y.items()}
print(f"guess your usual (training mean): HR floor RMSE {usual['hr_nadir']:.4f}, HRV RMSE {usual['rmssd_mean']:.4f}")
for r in rows:
    ex_hr = 1 - r["test_rmse_hr_nadir"] ** 2 / usual["hr_nadir"] ** 2; ex_hrv = 1 - r["test_rmse_rmssd_mean"] ** 2 / usual["rmssd_mean"] ** 2
    print(f"{r['model']:28s} BIC {r['BIC']:9.1f} q {r['q']:.3f} HR RMSE {r['test_rmse_hr_nadir']:.4f} ({ex_hr:.0%} explained)  "
          f"HRV RMSE {r['test_rmse_rmssd_mean']:.4f} ({ex_hrv:.0%})  effects {({k: round(v, 3) for k, v in r['effects'].items()})}")
for r in rows[1:]:
    v = ri.paired_bootstrap(ses[r["model"]]["hr_nadir"], ses[rows[0]["model"]]["hr_nadir"])
    print(f"{r['model']:28s} HR MSE change vs D2: {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]")
