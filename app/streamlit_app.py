"""Will it snow on Christmas? A live, Christmas-themed dashboard for the snowcast pipeline."""
import math
import random
import sys
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dash_data as dd  # noqa: E402

RED, GREEN, GOLD, SNOW, NIGHT = "#ff4d63", "#35c27f", "#f6c453", "#f4f9ff", "#0a1c2e"
REPO = "https://github.com/NiharikaMylabathula/white-christmas-mlops"

st.set_page_config(page_title="Will it snow on Christmas?", page_icon="❄️", layout="wide")


def snow_layer(n: int = 28) -> str:
    rnd = random.Random(7)
    flakes = "".join(
        f'<span class="flake" style="left:{rnd.randint(0, 99)}%;font-size:{rnd.randint(10, 22)}px;'
        f'animation-duration:{rnd.uniform(10, 22):.1f}s;animation-delay:-{rnd.uniform(0, 22):.1f}s;'
        f'--drift:{rnd.randint(-50, 50)}px;opacity:{rnd.uniform(0.3, 0.85):.2f}">❄</span>' for _ in range(n))
    return f'<div class="snow">{flakes}</div>'


def bulbs(n: int = 30) -> str:
    colors = [RED, GOLD, GREEN, "#5aa9ff"]
    out = "".join(
        f'<span class="bulb" style="--c:{colors[i % 4]};margin-top:{int(20 * math.sin(math.pi * i / (n - 1)))}px;'
        f'animation-delay:{(i % 5) * 0.45:.2f}s"></span>' for i in range(n))
    return f'<div class="bulbs">{out}</div>'


SCENE = (
    '<div class="scene"><div class="drift"></div><span class="deco tree1">🎄</span><span class="deco tree2">🎄</span>'
    '<span class="deco man">⛄</span><span class="deco gift">🎁</span></div>'
)
SLEIGH = '<div class="sleigh">🦌🦌🛷</div>'
ORN = [RED, GREEN, GOLD, "#5aa9ff"]

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Mountains+of+Christmas:wght@700&display=swap');
.stApp {{ background: radial-gradient(1200px 600px at 20% -10%, #17406a 0%, {NIGHT} 55%, #06121f 100%); }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.5rem; max-width: 1180px; position: relative; z-index: 2; }}
.snow {{ position: fixed; inset: 0; pointer-events: none; z-index: 1; overflow: hidden; }}
.flake {{ position: absolute; top: -8vh; color: {SNOW}; animation: fall linear infinite; }}
@keyframes fall {{ to {{ transform: translate(var(--drift), 112vh) rotate(220deg); }} }}
@media (prefers-reduced-motion: reduce) {{ .flake {{ animation: none; top: 20vh; }} }}
.hero {{ text-align: center; padding: 1.2rem 0 0.4rem; }}
.hero h1 {{ font-size: 3rem; margin: 0; letter-spacing: -0.5px; color: {SNOW}; }}
.hero h1 b {{ color: {RED}; }}
.hero p {{ color: #b9d3ec; font-size: 1.08rem; margin: .4rem 0 0; }}
.lights {{ height: 10px; margin: 6px auto 0; max-width: 760px; border-radius: 10px;
  background: repeating-linear-gradient(90deg, {RED} 0 22px, {GOLD} 22px 44px, {GREEN} 44px 66px, #5aa9ff 66px 88px);
  opacity: .85; filter: drop-shadow(0 0 6px rgba(255,255,255,.35)); }}
.count {{ display: flex; justify-content: center; gap: 14px; margin: 1.1rem 0 .3rem; }}
.count div {{ background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.14); border-radius: 16px;
  padding: 12px 26px; text-align: center; min-width: 110px; }}
.count span {{ display: block; font-size: 2.6rem; font-weight: 800; color: {GOLD}; line-height: 1.05; }}
.count small {{ color: #b9d3ec; text-transform: uppercase; letter-spacing: 2px; font-size: .72rem; }}
h2.sec {{ color: {SNOW}; font-size: 1.45rem; margin: 2rem 0 .3rem; }}
h2.sec::before {{ content: "❄ "; color: {RED}; }}
.sub {{ color: #9fbad4; font-size: .93rem; margin-bottom: .8rem; }}
.kpi {{ background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.12); border-radius: 14px;
  padding: 14px 16px; height: 100%; }}
.kpi .k {{ color: #9fbad4; font-size: .78rem; text-transform: uppercase; letter-spacing: 1.5px; }}
.kpi .v {{ color: {SNOW}; font-size: 1.6rem; font-weight: 800; }}
.kpi .d {{ color: #9fbad4; font-size: .82rem; }}
.card {{ background: linear-gradient(160deg, rgba(255,255,255,.09), rgba(255,255,255,.03));
  border: 1px solid rgba(255,255,255,.14); border-radius: 18px; padding: 16px 16px 12px; margin-bottom: 14px;
  position: relative; overflow: hidden; }}
.card::after {{ content: ""; position: absolute; left: 0; right: 0; top: 0; height: 4px;
  background: linear-gradient(90deg, {RED}, {GOLD}, {GREEN}); }}
.card .city {{ color: {SNOW}; font-weight: 700; font-size: 1.02rem; }}
.card .code {{ color: #7f9db8; font-size: .75rem; margin-left: 6px; font-weight: 500; }}
.card .pct {{ font-size: 2.7rem; font-weight: 800; color: {SNOW}; line-height: 1.1; margin: 4px 0; }}
.card .pct small {{ font-size: 1.2rem; color: #9fbad4; }}
.row {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; }}
.mkt {{ color: {GOLD}; font-weight: 600; font-size: .92rem; }}
.pill {{ border-radius: 999px; padding: 2px 10px; font-size: .8rem; font-weight: 700; }}
.up {{ background: rgba(53,194,127,.18); color: {GREEN}; }}
.down {{ background: rgba(255,77,99,.18); color: {RED}; }}
.flat {{ background: rgba(255,255,255,.1); color: #b9d3ec; }}
.src {{ color: #7f9db8; font-size: .76rem; margin-top: 6px; }}
.note {{ background: rgba(246,196,83,.08); border: 1px solid rgba(246,196,83,.35); color: #f3dfaa;
  border-radius: 12px; padding: 10px 14px; font-size: .9rem; }}
.foot {{ text-align: center; color: #6f8ca6; font-size: .82rem; margin: 2.2rem 0 1rem; }}
.foot a {{ color: #9fd0ff; }}
.hero h1 {{ font-family: 'Mountains of Christmas', 'Georgia', serif; font-size: 4.1rem; font-weight: 700;
  text-shadow: 0 0 24px rgba(255,255,255,.25); }}
.hero h1 b {{ text-shadow: 0 0 22px rgba(255,77,99,.75); }}
h2.sec {{ font-family: 'Mountains of Christmas', 'Georgia', serif; font-size: 2rem; }}
.star {{ font-size: 2.2rem; filter: drop-shadow(0 0 10px #f6c453); animation: glow 2.4s ease-in-out infinite; }}
@keyframes glow {{ 50% {{ filter: drop-shadow(0 0 22px #ffe08a); transform: scale(1.12); }} }}
.bulbs {{ display: flex; justify-content: space-between; max-width: 940px; margin: 4px auto 0; padding: 0 4px; }}
.bulb {{ position: relative; width: 13px; height: 19px; border-radius: 50% 50% 46% 46%; background: var(--c);
  box-shadow: 0 0 14px 4px var(--c); animation: twinkle 2.2s ease-in-out infinite; }}
.bulb::before {{ content: ""; position: absolute; top: -6px; left: 4px; width: 5px; height: 7px; background: #3a4d63;
  border-radius: 2px 2px 0 0; }}
@keyframes twinkle {{ 0%, 100% {{ opacity: 1; }} 50% {{ opacity: .3; }} }}
.sleigh {{ position: fixed; top: 54px; right: -12%; font-size: 2rem; z-index: 3; pointer-events: none;
  animation: fly 34s linear infinite; white-space: nowrap; filter: drop-shadow(0 0 8px rgba(255,255,255,.4)); }}
@keyframes fly {{ from {{ transform: translateX(0) translateY(0); }} 50% {{ transform: translateX(-60vw) translateY(26px); }}
  to {{ transform: translateX(-125vw) translateY(0); }} }}
.card::after {{ height: 6px; background: repeating-linear-gradient(135deg, #ff4d63 0 9px, #f4f9ff 9px 18px); }}
.card {{ transition: transform .2s ease, box-shadow .2s ease; }}
.card:hover {{ transform: translateY(-4px); box-shadow: 0 10px 26px rgba(0,0,0,.35), 0 0 18px rgba(255,77,99,.25); }}
.orn {{ position: absolute; top: 6px; right: 18px; width: 2px; height: 16px; background: #9fb3c8; }}
.orn::after {{ content: ""; position: absolute; top: 14px; left: -11px; width: 24px; height: 24px; border-radius: 50%;
  background: radial-gradient(circle at 32% 30%, #fff 0 7%, var(--c) 34%, rgba(0,0,0,.45) 100%);
  box-shadow: 0 0 12px var(--c); }}
.tier {{ color: #cfe6ff; font-size: .82rem; margin: 0 0 6px; }}
.ribbon {{ text-align: center; color: {GOLD}; letter-spacing: 10px; margin: 1.6rem 0 0; opacity: .8; }}
.scene .deco {{ position: fixed; bottom: 6px; z-index: 0; pointer-events: none; filter: drop-shadow(0 0 12px rgba(0,0,0,.4)); }}
.tree1 {{ left: 1.5vw; font-size: 92px; }}
.tree2 {{ left: 7vw; font-size: 62px; }}
.man {{ right: 2vw; font-size: 78px; }}
.gift {{ right: 8.5vw; font-size: 44px; }}
.drift {{ position: fixed; left: -4%; width: 108%; bottom: -46px; height: 100px; z-index: 0; pointer-events: none;
  background: radial-gradient(ellipse at 12% 100%, #eaf4ff 0 38%, transparent 39%),
              radial-gradient(ellipse at 42% 100%, #dcebf9 0 34%, transparent 35%),
              radial-gradient(ellipse at 72% 100%, #f4f9ff 0 40%, transparent 41%),
              radial-gradient(ellipse at 96% 100%, #e3effb 0 36%, transparent 37%); opacity: .9; }}
@media (max-width: 1150px) {{ .scene .deco {{ display: none; }} .hero h1 {{ font-size: 2.8rem; }} }}
@media (prefers-reduced-motion: reduce) {{ .bulb, .star, .sleigh {{ animation: none; }} }}
</style>
"""
st.markdown(CSS + snow_layer() + SCENE + SLEIGH, unsafe_allow_html=True)


@st.cache_data(ttl=600, show_spinner=False)
def load_all():
    return {"preds": dd.read_csv(dd.PREDICTIONS), "kalshi": dd.read_csv(dd.KALSHI),
            "outcomes": dd.read_csv(dd.OUTCOMES), "reg": dd.registry()}


def pct(x) -> str:
    return "—" if pd.isna(x) else f"{x * 100:.0f}"


def base_layout(fig, height=420):
    fig.update_layout(height=height, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=30, b=10),
                      font=dict(color=SNOW), legend=dict(orientation="h", y=1.1, x=0))
    return fig


target = dd.target_date()
data = load_all()
stations = dd.load_stations()
now = datetime.now(UTC)
days, hours = dd.countdown(target, now)
after = dd.event_started(target, now)

if after:
    tagline = ("A self-grading forecast for the 11 Kalshi snow-on-Christmas cities. "
               "The final forecast was locked before Christmas Day and is being graded.")
    tiles = ('<div><span>🔒</span><small>locked</small></div>'
             f'<div><span>🎄</span><small>{target.strftime("%b %-d")}</small></div>'
             '<div><span>🎁</span><small>grading</small></div>')
else:
    tagline = "A self-grading forecast for the 11 Kalshi snow-on-Christmas cities, updated every morning."
    tiles = (f'<div><span>{days}</span><small>days</small></div>'
             f'<div><span>{hours}</span><small>hours</small></div>'
             f'<div><span>🎁</span><small>{target.strftime("%b %-d")}</small></div>')

st.markdown(
    f"""<div class="hero"><div class="star">⭐</div><h1>Will it <b>snow</b> on Christmas?</h1>
    <p>{tagline}</p>
    {bulbs()}</div>
    <div class="count">{tiles}</div>""",
    unsafe_allow_html=True)
_, mid, _ = st.columns([2, 1, 2])
if mid.button("❄️ Let it snow!", width="stretch"):
    st.snow()

preds = data["preds"]
if preds is None:
    st.warning("No predictions published yet. The first daily run will populate this page.")
    st.stop()

latest = dd.final_predictions(preds, target) if after else dd.latest_predictions(preds)
market = dd.latest_market(data["kalshi"], target)
table = dd.compare(latest, market, stations)
mode, mode_detail = dd.forecast_mode(latest)
reg = data["reg"]
champ = reg.get("current") or {}
updated = pd.to_datetime(latest["run_at_utc"]).max().tz_convert(ZoneInfo("America/New_York"))

c1, c2, c3, c4 = st.columns(4)
if after:
    mode, mode_detail = "Final forecast", "Locked before Christmas Day; the daily runs have stopped"
kpis = [
    ("Today's engine" if not after else "Forecast status", mode, mode_detail),
    ("Backtest skill", f"{champ['skill']:+.2f}" if champ else "—", "vs. historical base rate (0 = no better)"),
    ("Predictions logged", f"{len(preds):,}", f"{preds['run_date'].nunique()} daily runs, timestamped in git"),
    ("Last updated", updated.strftime("%b %-d, %-I:%M %p"), "Eastern time"),
]
for col, (k, v, d) in zip((c1, c2, c3, c4), kpis, strict=True):
    col.markdown(f'<div class="kpi"><div class="k">{k}</div><div class="v">{v}</div><div class="d">{d}</div></div>',
                 unsafe_allow_html=True)

if mode == "Base rates":
    st.markdown(
        '<div class="note" style="margin-top:14px">🎅 <b>Honest status:</b> weather models can only see about a '
        'week ahead, so until then these numbers are the historical base rate for each city. The pipeline '
        'switches to live forecasts automatically as Christmas gets close.</div>', unsafe_allow_html=True)

# ---- today's odds -------------------------------------------------------------------------------------
if after:
    st.markdown('<h2 class="sec">The final odds</h2>'
                '<div class="sub">The locked model forecast for Dec 25 vs. the last Kalshi price before Christmas '
                'Day began.</div>', unsafe_allow_html=True)
else:
    st.markdown('<h2 class="sec">Today\'s odds</h2>'
                '<div class="sub">The model\'s probability of any new snow on Dec 25 vs. what the Kalshi market is '
                'pricing.</div>', unsafe_allow_html=True)
cols = st.columns(4)
for i, r in table.iterrows():
    edge = r["edge"]
    if str(r["source"]) == "climatology_fallback":
        pill = '<span class="pill flat">no forecast today</span>'
    elif pd.isna(edge):
        pill = '<span class="pill flat">no market</span>'
    elif edge >= 0.02:
        pill = f'<span class="pill up">▲ {edge * 100:+.0f} pts</span>'
    elif edge <= -0.02:
        pill = f'<span class="pill down">▼ {edge * 100:+.0f} pts</span>'
    else:
        pill = '<span class="pill flat">in line</span>'
    cols[i % 4].markdown(
        f'<div class="card" style="--n:{i}"><div class="orn" style="--c:{ORN[i % 4]}"></div>'
        f'<div class="city">{r["city"]}<span class="code">{r["station"]}</span></div>'
        f'<div class="pct">{pct(r["p_model"])}<small>%</small></div>'
        f'<div class="tier">{dd.snow_tier(r["p_model"])}</div>'
        f'<div class="row"><span class="mkt">Market {pct(r["p_market"])}%</span>{pill}</div>'
        f'<div class="src">{r["label"]} · {int(r["lead"])} day{"s" if int(r["lead"]) != 1 else ""} out</div></div>', unsafe_allow_html=True)

# ---- charts -------------------------------------------------------------------------------------------
tab_map, tab_bar, tab_trend = st.tabs(["🗺️ Snow map", "⚖️ Model vs market", "📉 The countdown"])

with tab_map:
    fig = go.Figure(go.Scattergeo(
        lon=table["lon"], lat=table["lat"], mode="markers+text", text=table["station"].str[1:],
        textposition="middle center", textfont=dict(size=10, color=NIGHT),
        marker=dict(size=18 + table["p_model"].fillna(0) * 70, color=table["p_model"], cmin=0, cmax=0.7,
                    colorscale=[[0, "#3b6f9e"], [0.5, "#b8dcff"], [1, "#ffffff"]], line=dict(color=RED, width=2),
                    opacity=0.95),
        customdata=table[["city", "p_model", "p_market"]].to_numpy(),
        hovertemplate="<b>%{customdata[0]}</b><br>Model: %{customdata[1]:.0%}<br>Market: %{customdata[2]:.0%}"
                      "<extra></extra>"))
    fig.update_geos(scope="usa", bgcolor="rgba(0,0,0,0)", landcolor="#123a5a", subunitcolor="#2a5b85",
                    lakecolor="#0a1c2e", showlakes=True, showsubunits=True)
    st.plotly_chart(base_layout(fig, 470), width="stretch")
    st.caption("Bigger, whiter bubbles = higher chance of snow on Christmas Day.")

with tab_bar:
    t = table.sort_values("p_model")
    fig = go.Figure()
    fig.add_bar(y=t["city"], x=t["p_base"], name="Base rate", orientation="h", marker_color="#4f7597")
    fig.add_bar(y=t["city"], x=t["p_market"], name="Kalshi market", orientation="h", marker_color=GOLD)
    fig.add_bar(y=t["city"], x=t["p_model"], name="Model", orientation="h", marker_color=RED)
    fig.update_layout(barmode="group", xaxis=dict(tickformat=".0%", range=[0, 1]))
    st.plotly_chart(base_layout(fig, 560), width="stretch")
    st.caption("The market is a benchmark only. It is never an input to the model.")

with tab_trend:
    tr, mt = dd.trend(preds), dd.market_trend(data["kalshi"], target)
    default = table["station"].head(4).tolist()
    pick = st.multiselect("Cities", table["station"].tolist(), default=default,
                          format_func=lambda c: table.set_index("station").loc[c, "city"])
    palette = [RED, GOLD, GREEN, "#5aa9ff", "#c792ea", "#ff9e64", "#7ee0e0", "#f78fb3", "#b8e986", "#ffd1a8", "#aab7c4"]
    fig = go.Figure()
    for i, code in enumerate(pick):
        name = table.set_index("station").loc[code, "city"]
        a = tr[tr["station"] == code]
        fig.add_scatter(x=a["run_date"], y=a["p_snow"], name=name, mode="lines+markers",
                        line=dict(color=palette[i % len(palette)], width=3), customdata=a["label"],
                        hovertemplate="%{x|%b %d}: %{y:.0%} (%{customdata})<extra>" + name + "</extra>")
        m = mt[mt["station"] == code]
        if len(m):
            fig.add_scatter(x=m["day"], y=m["p_market"], name=f"{name} (market)", mode="lines",
                            line=dict(color=palette[i % len(palette)], width=1.5, dash="dot"))
    fig.update_layout(yaxis=dict(tickformat=".0%", rangemode="tozero"), xaxis_title="Date of forecast")
    st.plotly_chart(base_layout(fig, 470), width="stretch")
    st.caption("Solid = the model's daily forecast for Dec 25. Dotted = the Kalshi price. Watch them converge or split.")

# ---- scorecard ----------------------------------------------------------------------------------------
st.markdown('<div class="ribbon">❄ ✦ 🎄 ✦ ❄</div><h2 class="sec">The scoreboard</h2>', unsafe_allow_html=True)
score = dd.scorecard(data["outcomes"], preds, data["kalshi"], target)
if score is None:
    if after:
        st.markdown(
            '<div class="note">🎁 <b>Grading in progress.</b> Christmas has passed and the forecast is locked. '
            'NOAA has not posted the Dec 25 reports yet; this section fills in as soon as it does, usually within '
            'a day or two. Win or lose, the result gets published.</div>', unsafe_allow_html=True)
    else:
        st.markdown(
            '<div class="note">🎁 <b>Revealed after Christmas.</b> Once NOAA posts the Dec 25 snow reports, this '
            'section grades three forecasters with the Brier score (lower is better): the model, the Kalshi '
            'market, and the plain historical base rate. Win or lose, the result gets published.</div>',
            unsafe_allow_html=True)
else:
    n_graded = len(score)
    if n_graded < len(stations):
        st.markdown(f'<div class="note">Graded {n_graded} of {len(stations)} stations so far. NOAA has not '
                    'reported the rest yet, so these numbers are partial.</div>', unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    for col, (name, key) in zip((m1, m2, m3), (("Model", "brier_model"), ("Kalshi market", "brier_market"),
                                              ("Base rate", "brier_base")), strict=True):
        col.metric(name, f"{score[key].mean():.3f}", help="Brier score, lower is better")
    show = score.merge(stations, on="station")[["city", "outcome", "p_snow", "p_market", "climatology"]]
    show["outcome"] = show["outcome"].map({1: "❄ snowed", 0: "☀ no snow"})
    st.dataframe(show.rename(columns={"p_snow": "model", "p_market": "market", "climatology": "base rate"}),
                 hide_index=True, width="stretch")
    verdict_md = dd.md_section(dd.read_text(dd.SCORECARD_MD), "Did the model win?")
    if verdict_md:
        st.markdown("**Did the model win?**")
        st.markdown(verdict_md)

# ---- under the hood -----------------------------------------------------------------------------------
st.markdown('<div class="ribbon">🎁 ✦ ❄ ✦ 🎁</div><h2 class="sec">Under the hood</h2>', unsafe_allow_html=True)
a, b = st.columns(2)
with a:
    st.markdown("**Model registry**")
    rows = []
    for slot, role in (("current", "Champion (published)"), ("fallback", "Fallback"),
                       ("challenger", "Shadow challenger (not published)")):
        m = reg.get(slot)
        if m:
            rows.append({"Role": role, "Version": f"v{m['version']}", "Model": m.get("model", ""),
                         "Backtest skill": f"{m['skill']:+.3f}", "Trained": m["trained_at"][:10]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("A new model is promoted only if it beats the base rate and the model it replaces.")
with b:
    st.markdown("**What publishes where**")
    st.markdown("- **8+ days out:** historical base rate (no skill measured, so none claimed)\n"
                "- **1 to 6 days:** multi-model forecast (best-match plus ICON, GEM, UK Met Office, Météo-France)\n"
                "- **7 days, or a feed is down:** simpler backup model\n"
                "- **Always:** a shadow challenger is scored but never published")

with st.expander("How it works, and what could be wrong"):
    st.markdown(
        """
**Question.** Does any new snow, including a trace, get recorded at the station on Dec 25 (local day)? That is
Kalshi's rule. Snow already on the ground does not count.

**Pipeline.** NOAA station history gives the answers for 1991 to today. Archived weather forecasts 1 to 7 days
ahead from several models are the inputs. A logistic regression learns how forecasts map to snow. Every morning a
GitHub Action pulls fresh forecasts, scores each city, and commits a timestamped row to an append-only log.
A weekly job retrains and opens a pull request if a model earns promotion.

**Scoring.** Skill = 1 minus (the model's Brier score / the base rate's Brier score). Zero means no better than history.

**Caveats.**
- The backtest covers only about two winters plus the current one for the multi-model inputs.
- Training uses archived forecasts; live forecasts can behave slightly differently.
- Kalshi settles on The Weather Company's reports; the training history comes from NOAA.
- Seattle: the champion backtested worse there than the simpler model, so watch that card.
- This is a portfolio project, not betting or financial advice.
""")

st.markdown(f'<div class="foot"><div style="font-size:1.6rem;margin-bottom:4px">🎄 Merry Christmas 🎄</div>❄ Built with Python, scikit-learn, GitHub Actions and Streamlit · '
            f'<a href="{REPO}" target="_blank">Code and prediction log on GitHub</a> · not financial advice ❄</div>',
            unsafe_allow_html=True)
