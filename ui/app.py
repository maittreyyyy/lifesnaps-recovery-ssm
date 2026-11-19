"""Morning recovery tracker built on the LifeSnaps state space model.

A "morning brief" for one person: a recovery dial, what last night looked like compared with their usual,
the last two weeks at a glance, and a planner for tonight. Data are replayed one morning at a time from the
LifeSnaps study, as if a watch had just synced.
Run from the repository root:  streamlit run ui/app.py
"""
import json
import math
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

D = Path(__file__).resolve().parents[1] / "data" / "processed" / "d2"
st.set_page_config(page_title="Morning recovery", page_icon="🌅", layout="wide")

# ---------------------------------------------------------------- look and feel
INK, MUTED, PAPER, CARD, LINE = "#1D2433", "#5B6475", "#FAF6EE", "#FFFFFF", "#E7E0D2"
GOOD, MID, LOW, ACCENT = "#2E8B6E", "#C9A227", "#D0583C", "#3E5BA9"
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,700&family=Inter:wght@400;500;600&display=swap');
.stApp {{ background: {PAPER}; }}
html, body, [class*="css"], .stMarkdown, p, label {{ font-family: 'Inter', sans-serif; color: {INK}; }}
#MainMenu, footer, header[data-testid="stHeader"] {{ visibility: hidden; height: 0; }}
.block-container {{ padding-top: 1.6rem; max-width: 1180px; }}
section[data-testid="stSidebar"] {{ background: #F1EBDD; border-right: 1px solid {LINE}; }}
h1, h2, h3, .serif {{ font-family: 'Fraunces', Georgia, serif !important; color: {INK}; letter-spacing: -0.01em; }}
.kicker {{ font-size: 0.78rem; font-weight: 600; letter-spacing: 0.14em; text-transform: uppercase; color: {MUTED}; }}
.card {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 18px; padding: 22px 24px; }}
.chip {{ display: inline-block; padding: 6px 12px; margin: 0 8px 8px 0; border-radius: 999px; background: #F1EBDD; font-size: 0.9rem; }}
.sig {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 16px; padding: 16px 18px; height: 100%; }}
.sig .name {{ font-size: 0.82rem; color: {MUTED}; }}
.sig .val {{ font-family: 'Fraunces', Georgia, serif; font-size: 1.45rem; font-weight: 700; margin-top: 4px; }}
.sig .why {{ font-size: 0.82rem; color: {MUTED}; margin-top: 6px; }}
.ribbon {{ display: flex; gap: 6px; align-items: flex-end; }}
.ribbon .d {{ flex: 1; text-align: center; font-size: 0.7rem; color: {MUTED}; }}
.ribbon .b {{ border-radius: 8px; margin-bottom: 6px; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 6px; }}
.stTabs button[data-baseweb="tab"] {{ background: #F1EBDD; border-radius: 999px; padding: 6px 20px !important; height: auto; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none; }}
.stTabs button[aria-selected="true"] {{ background: {INK} !important; color: {PAPER} !important; }}
.stTabs [aria-selected="true"] p {{ color: {PAPER} !important; }}
</style>
""", unsafe_allow_html=True)

if not (D / "params.json").exists():
    st.error(f"Model outputs not found in {D}. Run the export cell of notebooks/lifesnaps_analysis.ipynb "
             "and unzip d2_export.zip there.")
    st.stop()


# ---------------------------------------------------------------- data and model
@st.cache_data
def load():
    days = pd.read_parquet(D / "daily_states.parquet")
    reps = pd.read_parquet(D / "mood_reports.parquet")
    prm = json.load(open(D / "params.json"))
    days["date"] = pd.to_datetime(days["date"]); reps["date"] = pd.to_datetime(reps["date"])
    return days, reps, prm


days, reps, prm = load()
CS = np.array(prm["CS"]); ALL = prm["all"]; phiS = np.array(prm["phiS"]); BS = np.array(prm["BS"])

# Orient the hidden states so higher always means a worse night (the model fixes rotation, not sign)
i_nadir, i_wake = ALL.index("hr_nadir"), ALL.index("wake_per_h")
strain_sign = 1.0 if CS[i_nadir, 0] > 0 else -1.0
dis_idx = int(np.argmax(np.abs(CS[i_wake, :])))
dis_sign = 1.0 if CS[i_wake, dis_idx] > 0 else -1.0
days["strain"] = strain_sign * days["state1"]
days["disruption"] = dis_sign * days[f"state{dis_idx + 1}"]


def score(strain):
    """Recovery score 0 to 100 from strain in SD units; 50 is the person's usual night."""
    return 100 * (1 - 0.5 * (1 + math.erf(strain / math.sqrt(2))))


def band(sc):
    if sc >= 65: return "Well recovered", GOOD
    if sc >= 40: return "About usual", MID
    return "Under recovered", LOW


def compare(z, higher, lower, usual="Usual"):
    if z is None or (isinstance(z, float) and np.isnan(z)): return "No data"
    return higher if z > 0.5 else lower if z < -0.5 else usual


days["score"] = days.strain.map(score)


def dial(sc, color, size=220):
    """A circular gauge drawn as SVG."""
    r, c = 90, 2 * math.pi * 90
    filled = c * sc / 100
    return f"""
<svg width="{size}" height="{size}" viewBox="0 0 220 220">
  <circle cx="110" cy="110" r="{r}" fill="none" stroke="{LINE}" stroke-width="16"/>
  <circle cx="110" cy="110" r="{r}" fill="none" stroke="{color}" stroke-width="16" stroke-linecap="round"
          stroke-dasharray="{filled:.1f} {c:.1f}" transform="rotate(-90 110 110)"/>
  <text x="110" y="118" text-anchor="middle" font-family="Fraunces, Georgia, serif" font-size="64" font-weight="700" fill="{INK}">{sc:.0f}</text>
  <text x="110" y="148" text-anchor="middle" font-family="Inter, sans-serif" font-size="13" fill="{MUTED}">out of 100</text>
</svg>"""


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("<div class='kicker'>Morning recovery</div><h3 style='margin-top:4px'>Your brief</h3>", unsafe_allow_html=True)
    counts = days.groupby("id").hr_nadir.count().sort_values(ascending=False)
    pid = st.selectbox("Person", counts.index, format_func=lambda i: f"Participant {i[-6:]} · {counts[i]} nights")
    g = days[days.id == pid].sort_values("date").reset_index(drop=True)
    day_ix = st.slider("Morning", 1, len(g), len(g), help="Replays the study one morning at a time, as if your watch had just synced.")
    st.caption(f"{g.date.iloc[day_ix - 1]:%A, %d %B %Y}")
    st.markdown("---")
    st.caption("Demo data from the LifeSnaps study (Fitbit Sense, 2021 to 2022). A live watch connection is planned.")

gv = g.iloc[:day_ix].copy(); today = gv.iloc[-1]; yest = gv.iloc[-2] if len(gv) > 1 else None
sc = today.score; label, color = band(sc)

# ---------------------------------------------------------------- header
st.markdown(f"<div class='kicker'>{today.date:%A %d %B}</div>"
            f"<h1 style='margin:2px 0 18px 0;font-size:2.6rem'>Good morning. Here is your night, in brief.</h1>",
            unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["Today", "Trend", "How it works"])

# ---------------------------------------------------------------- today
with tab1:
    left, right = st.columns([1, 1.35], gap="large")
    with left:
        delta = "" if yest is None else f"{sc - yest.score:+.0f} since yesterday"
        st.markdown(f"<div class='card' style='text-align:center'>{dial(sc, color)}"
                    f"<div class='serif' style='font-size:1.5rem;font-weight:700;color:{color}'>{label}</div>"
                    f"<div style='color:{MUTED};font-size:0.9rem;margin-top:4px'>{delta} · 50 is your usual night</div></div>",
                    unsafe_allow_html=True)
    with right:
        hr_txt = compare(today.hr_nadir, "higher than usual", "lower than usual", "about usual")
        hv_txt = compare(today.rmssd_mean, "higher than usual", "lower than usual", "about usual")
        if np.isnan(today.hr_nadir):
            story = "Your watch did not record last night, so this score is carried forward from recent days."
        elif sc >= 65:
            story = f"Your heart rate floor was {hr_txt} and your HRV {hv_txt}. Your body settled well overnight."
        elif sc < 40:
            story = (f"Your heart rate floor was {hr_txt} and your HRV {hv_txt}. This often follows a short night, "
                     "a hard day, alcohol, stress or the start of an illness. An easier day may help.")
        else:
            story = f"Your heart rate floor was {hr_txt} and your HRV {hv_txt}. A fairly typical night for you."
        st.markdown(f"<div class='kicker'>What happened overnight</div>"
                    f"<p class='serif' style='font-size:1.35rem;line-height:1.45;margin:8px 0 18px 0'>{story}</p>",
                    unsafe_allow_html=True)
        sigs = [("Lowest heart rate", compare(today.hr_nadir, "Higher", "Lower"), "Lower means better recovery"),
                ("Heart rate variability", compare(today.rmssd_mean, "Higher", "Lower"), "Higher means better recovery"),
                ("Sleep disruption", compare(today.disruption, "More", "Less"), "Wake ups and deep sleep"),
                ("Sleep length", compare(today.minutesAsleep, "Longer", "Shorter"), "Compared with your usual")]
        cols = st.columns(4)
        for col, (name, val, why) in zip(cols, sigs):
            col.markdown(f"<div class='sig'><div class='name'>{name}</div><div class='val'>{val}</div>"
                         f"<div class='why'>{why}</div></div>", unsafe_allow_html=True)

    # last 14 nights ribbon
    st.markdown("<div style='height:22px'></div><div class='kicker'>Your last two weeks</div>", unsafe_allow_html=True)
    last = gv.tail(14)
    bars = ""
    for _, r in last.iterrows():
        h = 18 + 0.62 * r.score; _, cl = band(r.score)
        outline = f"outline:2px solid {INK};outline-offset:2px;" if r.date == today.date else ""
        bars += (f"<div class='d'><div class='b' style='height:{h:.0f}px;background:{cl};opacity:.85;{outline}'"
                 f" title='{r.date:%d %b}: {r.score:.0f}'></div>{r.date:%a}<br>{r.date:%d}</div>")
    st.markdown(f"<div class='card'><div class='ribbon'>{bars}</div></div>", unsafe_allow_html=True)

    # planner
    st.markdown("<div style='height:22px'></div><div class='kicker'>Plan tonight</div>", unsafe_allow_html=True)
    LEVELS = {"Much less": -2.0, "Less": -1.0, "Usual": 0.0, "More": 1.0, "Much more": 2.0}
    p1, p2, p3 = st.columns([1, 1, 1.2], gap="large")
    sleep_lvl = p1.radio("Sleep tonight", list(LEVELS), index=2, horizontal=False)
    act_lvl = p2.radio("Activity today", list(LEVELS), index=2, horizontal=False)
    u = strain_sign * (BS[0, 0] * LEVELS[sleep_lvl] + BS[0, 1] * LEVELS[act_lvl])
    path = [today.strain] + [phiS[0] ** (j - 1) * (phiS[0] * today.strain + u) for j in range(1, 4)]
    fc = pd.DataFrame({"day": ["Today", "Tomorrow", "Day 2", "Day 3"], "order": range(4), "score": [score(v) for v in path]})
    tlabel, tcolor = band(fc.score[1])
    with p3:
        st.markdown(f"<div class='card' style='text-align:center'><div class='kicker'>Tomorrow morning</div>"
                    f"{dial(fc.score[1], tcolor, size=150)}"
                    f"<div class='serif' style='font-size:1.15rem;font-weight:700;color:{tcolor}'>{tlabel}</div></div>",
                    unsafe_allow_html=True)
    zones = pd.DataFrame({"y0": [0, 40, 65], "y1": [40, 65, 100], "c": [LOW, MID, GOOD]})
    base = alt.Chart(fc).encode(x=alt.X("day:N", sort=list(fc.day), title=None, axis=alt.Axis(labelAngle=0)))
    chart = (alt.Chart(zones).mark_rect(opacity=0.07).encode(y="y0:Q", y2="y1:Q", color=alt.Color("c:N", scale=None))
             + base.mark_line(color=ACCENT, strokeWidth=3)
                   .encode(y=alt.Y("score:Q", scale=alt.Scale(domain=[0, 100]), title="Recovery score"))
             + base.mark_circle(color=ACCENT, size=90).encode(y="score:Q", tooltip=[alt.Tooltip("score:Q", format=".0f")])
             ).properties(height=220).configure_view(strokeWidth=0).configure_axis(grid=False, labelColor=MUTED, titleColor=MUTED)
    st.altair_chart(chart, use_container_width=True)
    st.caption("Your body tends to bounce back within a day or two, so tonight's choice mostly shapes tomorrow.")

    r_today = reps[(reps.id == pid) & (reps.date == today.date)]
    st.markdown("<div class='kicker' style='margin-top:10px'>How you said you felt</div>", unsafe_allow_html=True)
    chips = "".join(f"<span class='chip'>{t:%H:%M} · {m.capitalize()}</span>" for t, m in zip(r_today.t, r_today.MOOD))
    st.markdown(chips or f"<span style='color:{MUTED}'>No check ins today.</span>", unsafe_allow_html=True)
    st.caption("Mood is shown beside recovery, not predicted from it: in this study, how people felt did not follow their recovery.")

# ---------------------------------------------------------------- trend
with tab2:
    good = (gv.score >= 65).mean() * 100; bad = (gv.score < 40).mean() * 100
    short = gv[gv.minutesAsleep < -1]
    k1, k2, k3 = st.columns(3)
    for col, name, val in [(k1, "Well recovered mornings", f"{good:.0f}%"), (k2, "Under recovered mornings", f"{bad:.0f}%"),
                           (k3, "Average score after a short night", f"{short.score.mean():.0f}" if len(short) else "None")]:
        col.markdown(f"<div class='sig'><div class='name'>{name}</div><div class='val'>{val}</div></div>", unsafe_allow_html=True)
    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
    tr = gv[["date", "score"]].copy(); tr["short night"] = gv.minutesAsleep < -1
    line = alt.Chart(tr).mark_line(color=ACCENT, strokeWidth=2).encode(
        x=alt.X("date:T", title=None), y=alt.Y("score:Q", scale=alt.Scale(domain=[0, 100]), title="Recovery score"))
    pts = alt.Chart(tr[tr["short night"]]).mark_circle(color=LOW, size=70).encode(
        x="date:T", y="score:Q", tooltip=[alt.Tooltip("date:T", format="%d %b"), alt.Tooltip("score:Q", format=".0f")])
    mid = alt.Chart(pd.DataFrame({"y": [50]})).mark_rule(strokeDash=[4, 4], color=MUTED).encode(y="y:Q")
    st.altair_chart((line + pts + mid).properties(height=260).configure_view(strokeWidth=0)
                    .configure_axis(grid=False, labelColor=MUTED, titleColor=MUTED), use_container_width=True)
    st.caption("Red dots mark nights more than one standard deviation shorter than your usual sleep; the dashed line is your usual.")
    rr = reps[(reps.id == pid) & (reps.date <= today.date)].copy(); rr["mood"] = rr.MOOD.str.capitalize()
    moods = [m.capitalize() for m in prm["cats"]]
    st.altair_chart(alt.Chart(rr).mark_circle(size=40, color="#7A5C9E").encode(
        x=alt.X("t:T", title=None), y=alt.Y("mood:N", sort=moods, title="How you felt"),
        tooltip=[alt.Tooltip("t:T", format="%d %b %H:%M"), "mood:N"]).properties(height=220)
        .configure_view(strokeWidth=0).configure_axis(grid=False, labelColor=MUTED, titleColor=MUTED), use_container_width=True)

# ---------------------------------------------------------------- how it works
with tab3:
    st.markdown("""
<div class='card'>
<div class='kicker'>What the score is</div>
<p>Each night your watch records your heart rate every few seconds, your heart rate variability every five minutes,
your sleep stages and your skin temperature. The model compares last night with your own usual nights and estimates a
hidden <i>recovery</i> level, mostly from how low your heart rate went and how high your HRV was. 50 is a usual night for you.</p>
<div class='kicker' style='margin-top:14px'>What changes it</div>
<p>Sleeping longer raises tomorrow's score; a more active day lowers it a little. The effect of one night fades within about a day.</p>
<div class='kicker' style='margin-top:14px'>What it does not do</div>
<p>It does not diagnose anything, and in this study it did not predict mood.</p>
</div>""", unsafe_allow_html=True)
    with st.expander("Technical details (for reviewers)"):
        st.markdown(f"Linear Gaussian state space model fitted by maximum likelihood with a Kalman filter; "
                    f"{len(phiS)} hidden states chosen by BIC (autonomic strain, within night trajectory, sleep fragmentation). "
                    f"Recovery score = 100 × (1 − Φ(strain)). Hidden Markov model with {len(prm['hmm_theta'])} regimes.")
        st.markdown("**Held out mood classification** (chance 0.143)")
        st.dataframe(pd.concat([pd.DataFrame(prm["res_lr"]), pd.DataFrame(prm["res_x"]).iloc[1:]], ignore_index=True), hide_index=True)
        st.markdown("**Hidden state loadings**")
        st.dataframe(pd.DataFrame(CS, index=ALL, columns=[f"state {s + 1}" for s in range(len(phiS))]).round(2))
        st.markdown("**Cleaning funnel**")
        st.dataframe(pd.DataFrame(prm["funnel"]), hide_index=True)
