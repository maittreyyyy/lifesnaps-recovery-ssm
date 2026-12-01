"""LSTM baseline for next mood report (Deliverable 3).

Answers the question whether a flexible sequence model finds a link between night
physiology and reported mood that the linear models miss.

Setup matches the logistic models in the notebook exactly:
  * reports: data/processed/d3/mood_reports.parquet (7 moods), people with at least 14 reports
  * previous mood counts only if reported within 36 h
  * test set: last 30% of each person's reports; the sequence runs through all reports,
    loss is computed on training positions only, so the model never sees a test label
  * metric: balanced accuracy over the 7 moods, compared with the same logistic baseline,
    with a bootstrap over people (paired differences)

Two inputs:
  A. mood history only: previous mood, time of day
  B. A plus the recovery state x only (one physiological input, plus a presence flag)
  C. A plus the night: 10 per person z scored night features, the recovery state x,
     and an indicator for each that the value is present

Run:  python src/lstm_baseline.py   (writes results/d3/lstm_*.png and results/d3/lstm_metrics.json)
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "processed" / "d3"
OUT = ROOT / "results" / "d3"; OUT.mkdir(parents=True, exist_ok=True)

VALID = ["RESTED/RELAXED", "TIRED", "NEUTRAL", "HAPPY", "TENSE/ANXIOUS", "ALERT", "SAD"]
SLOTS = ["night", "morning", "afternoon", "evening"]
F = ["minutesAsleep", "hr_nadir", "nadir_frac", "hr_drop", "rmssd_mean", "rmssd_late_minus_early",
     "deep_frac", "deep_first_half", "wake_per_h", "temp_mean"]
NIGHT = F + ["x"]
MIN_REPORTS, TEST_FRAC, VAL_FRAC = 14, 0.3, 0.15
SEEDS, HIDDEN, EPOCHS, PATIENCE = 5, 32, 300, 30


# ---------- data, built exactly as in the notebook's logistic cell ----------
def load():
    d = pd.read_parquet(D / "daily_states.parquet"); d["date"] = pd.to_datetime(d.date)
    r = pd.read_parquet(D / "mood_reports.parquet"); r["date"] = pd.to_datetime(r.date); r["t"] = pd.to_datetime(r.t)
    r = r.sort_values(["id", "t"]).reset_index(drop=True); g = r.groupby("id")
    r["prev"] = g.MOOD.shift(1).where(r.t - g.t.shift(1) <= pd.Timedelta("36h")).fillna("none")
    r = r.merge(d[["id", "date"] + NIGHT], on=["id", "date"], how="left")
    r = r[r.id.map(r.groupby("id").size()) >= MIN_REPORTS].copy()
    r["rank"] = r.groupby("id").t.rank(pct=True)
    r["split"] = np.where(r["rank"] > 1 - TEST_FRAC, "test",
                 np.where(r["rank"] > 1 - TEST_FRAC - VAL_FRAC, "val", "train"))
    return r.reset_index(drop=True)


def features(r, night):
    X = [pd.get_dummies(pd.Categorical(r.prev, VALID + ["none"])).to_numpy(float),
         pd.get_dummies(pd.Categorical(r.slot.astype(str), SLOTS)).to_numpy(float)]
    if night:                                   # night: a list of columns to add
        X += [r[night].fillna(0).to_numpy(float), r[night].notna().to_numpy(float)]
    return np.hstack(X)


def to_sequences(r, X):
    y = r.MOOD.map({m: i for i, m in enumerate(VALID)}).to_numpy()
    seqs = []
    for pid, idx in r.groupby("id", sort=False).indices.items():
        seqs.append((pid, torch.tensor(X[idx], dtype=torch.float32), torch.tensor(y[idx]), r.split.to_numpy()[idx], idx))
    return seqs


# ---------- model ----------
class MoodLSTM(nn.Module):
    def __init__(self, n_in, hidden=HIDDEN, n_out=len(VALID)):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(hidden, n_out)

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.head(self.drop(h))


def pad(seqs):
    T = max(len(s[1]) for s in seqs)
    X = torch.zeros(len(seqs), T, seqs[0][1].shape[1]); Y = torch.full((len(seqs), T), -1, dtype=torch.long)
    S = np.full((len(seqs), T), "", dtype=object)
    for i, (_, x, y, sp, _) in enumerate(seqs):
        X[i, :len(x)] = x; Y[i, :len(y)] = y; S[i, :len(sp)] = sp
    return X, Y, S


def train_one(seqs, seed, class_w):
    torch.manual_seed(seed); np.random.seed(seed)
    X, Y, S = pad(seqs)
    m_tr = torch.tensor(S == "train"); m_va = torch.tensor(S == "val")
    model = MoodLSTM(X.shape[2]); opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss(weight=class_w, reduction="sum")
    best, best_state, wait, curve = np.inf, None, 0, []
    for ep in range(EPOCHS):
        model.train(); opt.zero_grad()
        out = model(X)
        loss = lossf(out[m_tr], Y[m_tr]) / m_tr.sum()
        loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.no_grad():
            out = model(X); vl = (lossf(out[m_va], Y[m_va]) / m_va.sum()).item()
        curve.append((loss.item(), vl))
        if vl < best - 1e-4: best, best_state, wait = vl, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= PATIENCE: break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        prob = torch.softmax(model(X), -1).numpy()
    return prob, curve


def run(r, night):
    X = features(r, night); seqs = to_sequences(r, X)
    ytr = r.MOOD[r.split == "train"].map({m: i for i, m in enumerate(VALID)}).to_numpy()
    cnt = np.bincount(ytr, minlength=len(VALID)); class_w = torch.tensor(len(ytr) / (len(VALID) * np.maximum(cnt, 1)), dtype=torch.float32)
    probs, curves = [], []
    for s in range(SEEDS):
        p, c = train_one(seqs, s, class_w); probs.append(p); curves.append(c)
    P = np.mean(probs, 0)                       # ensemble over seeds
    pred = np.empty(len(r), dtype=object)
    for i, (_, _, _, _, idx) in enumerate(seqs):
        pred[idx] = np.array(VALID)[P[i, :len(idx)].argmax(-1)]
    return pred, curves


def logistic(r, cols):
    def design(df):
        o = pd.get_dummies(df[["slot", "prev"]].astype(str))
        for c in cols: o[c] = df[c].fillna(0); o[c + "_obs"] = df[c].notna().astype(int)
        return o.astype(float)
    tr = r[r.split != "test"]; te = r[r.split == "test"]
    Xtr = design(tr); Xte = design(te).reindex(columns=Xtr.columns, fill_value=0)
    p = np.empty(len(r), dtype=object)
    p[te.index] = LogisticRegression(max_iter=3000, class_weight="balanced").fit(Xtr, tr.MOOD).predict(Xte)
    return p


def bootstrap(y, preds, base, ids, B=2000, seed=0):
    rng = np.random.default_rng(seed); up = np.unique(ids); idx = {u: np.where(ids == u)[0] for u in up}
    out = {k: [] for k in preds}
    for _ in range(B):
        s = np.concatenate([idx[u] for u in rng.choice(up, len(up))])
        b0 = balanced_accuracy_score(y[s], base[s])
        for k, p in preds.items(): out[k].append(balanced_accuracy_score(y[s], p[s]) - b0)
    return {k: (float(np.mean(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), float(np.mean(np.array(v) > 0))) for k, v in out.items()}


if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    r = load(); te = r.split.to_numpy() == "test"
    print(f"{len(r)} reports, {r.id.nunique()} people, {te.sum()} test reports")
    preds = {"LSTM: mood history": run(r, None), "LSTM: + recovery state": run(r, ["x"]),
             "LSTM: + night and recovery state": run(r, NIGHT)}
    curves = {k: v[1] for k, v in preds.items()}; preds = {k: v[0] for k, v in preds.items()}
    preds["logistic: + recovery state"] = logistic(r, ["x"])
    base = logistic(r, [])
    y = r.MOOD.to_numpy()[te]; ids = r.id.to_numpy()[te]
    P = {k: v[te] for k, v in preds.items()}; b = base[te]
    cf = r.prev.to_numpy()[te]; m = cf != "none"
    rows = [("carry forward (previous mood)", balanced_accuracy_score(y[m], cf[m]), f1_score(y[m], cf[m], average="macro")),
            ("logistic: time + previous mood", balanced_accuracy_score(y, b), f1_score(y, b, average="macro"))]
    rows += [(k, balanced_accuracy_score(y, p), f1_score(y, p, average="macro")) for k, p in P.items()]
    res = pd.DataFrame(rows, columns=["model", "bal_acc", "macro_f1"]).round(3)
    bs = bootstrap(y, P, b, ids)
    res["gain_vs_logistic_base"] = res.model.map(lambda k: f"{bs[k][0]:+.3f} [{bs[k][1]:+.3f}, {bs[k][2]:+.3f}]" if k in bs else "")
    print(res.to_string(index=False))
    hist = P["LSTM: mood history"]          # does physiology add anything inside the LSTM?
    bs_hist = bootstrap(y, {k: P[k] for k in ["LSTM: + recovery state", "LSTM: + night and recovery state"]}, hist, ids)
    for k, v in bs_hist.items():
        print(f"{k} minus LSTM mood history: {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}], share of resamples with a gain {v[3]:.2f}")

    fig, ax = plt.subplots(1, 3, figsize=(15, 3.6), sharey=True)
    for a, (k, cs) in zip(ax, curves.items()):
        for c in cs:
            c = np.array(c); a.plot(c[:, 0], c="#2F63C8", alpha=.5, lw=1); a.plot(c[:, 1], c="#C2691E", alpha=.5, lw=1)
        a.set_title(k, fontsize=10); a.set_xlabel("epoch")
    ax[0].set_ylabel("weighted cross entropy"); ax[0].plot([], c="#2F63C8", label="train"); ax[0].plot([], c="#C2691E", label="validation"); ax[0].legend()
    fig.tight_layout(); fig.savefig(OUT / "lstm_loss_curves.png", dpi=160)

    best = "LSTM: + recovery state"
    cm = confusion_matrix(y, P[best], labels=VALID, normalize="true")
    fig, a = plt.subplots(figsize=(5.6, 4.8)); im = a.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    short = ["Rested", "Tired", "Neutral", "Happy", "Tense", "Alert", "Sad"]
    a.set_xticks(range(7), short, rotation=45); a.set_yticks(range(7), short); a.set_xlabel("predicted"); a.set_ylabel("reported")
    for i in range(7):
        for j in range(7): a.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if cm[i, j] > .5 else "black")
    a.set_title(best, fontsize=10); fig.colorbar(im, fraction=.046); fig.tight_layout(); fig.savefig(OUT / "lstm_confusion.png", dpi=160)

    json.dump({"table": res.to_dict(orient="records"), "bootstrap_vs_logistic_base": bs, "bootstrap_vs_lstm_history": bs_hist,
               "setup": {"reports": int(len(r)), "people": int(r.id.nunique()), "test_reports": int(te.sum()),
                         "seeds": SEEDS, "hidden": HIDDEN}}, open(OUT / "lstm_metrics.json", "w"), indent=1)
