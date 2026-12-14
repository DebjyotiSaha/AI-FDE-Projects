"""Resources shared by all pages: one MCP connection, one agent, one answer cache per app process."""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from predist import retrieval as R                      # noqa: E402
from predist.agent import SubstationAgent, data_version  # noqa: E402
from predist.cache import AnswerCache                    # noqa: E402
from predist.toolbox import MCPToolbox                   # noqa: E402

APP_NAME = "Substation Intelligence Agent"
MODEL = "gpt-4o-mini"
CACHE_FILE = ROOT / "data" / "processed" / "cache" / "answer_cache.json"
COLORS = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100",
          "fault": "#d03b3b", "grey": "#9a9893"}
SIGNAL_LABELS = {"y_heat_power": "heat power vs expected", "y_return_temp": "return temperature vs expected",
                 "r_hc1_tracking_error": "heating supply - setpoint", "r_dhw_tracking_error": "hot water supply - setpoint"}


@st.cache_resource(show_spinner="Starting the MCP server ...")
def get_toolbox():
    return MCPToolbox()


@st.cache_resource(show_spinner=False)
def get_cache():
    client = R.get_client()
    cache = AnswerCache(embed=lambda texts: R.embed_texts(texts, client=client), threshold=0.95,
                        data_version=data_version())
    cache.load(CACHE_FILE)
    return cache


@st.cache_resource(show_spinner="Preparing the agent ...")
def get_agent():
    return SubstationAgent(get_toolbox(), model=MODEL, cache=get_cache())


def setup_error() -> str | None:
    """A readable message if the app cannot start (no API key, MCP server failure), else None."""
    try:
        R.get_client()
    except RuntimeError as err:
        return f"OpenAI API key missing. {err}"
    try:
        get_toolbox()
    except Exception as err:                                  # noqa: BLE001 - show any start-up problem
        return f"The MCP server did not start: {err}"
    return None


def call_tool(name: str, **arguments) -> dict:
    """Call an MCP tool directly (no LLM) - used by the explorer and about pages."""
    return get_toolbox().call(name, arguments)


def md_safe(text: str) -> str:
    """Streamlit markdown treats $...$ as LaTeX; escape dollar signs."""
    return text.replace("$", r"\$")


def chart_frame(chart: dict, keys: dict) -> pd.DataFrame:
    """Turn a tool's chart payload into a DataFrame indexed by time (None -> NaN)."""
    idx = pd.to_datetime(chart["time"])
    return pd.DataFrame({label: pd.to_numeric(pd.Series(values, index=idx), errors="coerce")
                         for label, values in keys.items()})


# note: st.line_chart assigns `color` to the columns in ALPHABETICAL order - column names are chosen so that
# the colour list lines up ("score" < "threshold", "actual" < "expected").
def show_anomaly_chart(chart: dict, height: int = 220):
    df = chart_frame(chart, {"score": chart["scores"]["combined"]})
    df["threshold"] = chart["threshold"]
    st.line_chart(df, height=height, color=[COLORS["blue"], COLORS["fault"]])
    top = chart.get("top_signal")
    if top and chart.get("top_signal_expected") is not None:
        st.caption(f"Strongest signal: {SIGNAL_LABELS.get(top, top)} - actual vs expected by the normal-behaviour model")
        df2 = chart_frame(chart, {"actual": chart["top_signal_actual"], "expected": chart["top_signal_expected"]})
        st.line_chart(df2, height=height, color=[COLORS["orange"], COLORS["grey"]])


def show_bar_chart(chart: dict, height: int | None = None):
    """Horizontal bars, largest first, full category labels (Altair ships with Streamlit)."""
    import altair as alt
    label = chart["value_label"]
    df = pd.DataFrame({"category": chart["categories"], "value": chart["values"]})
    is_rate = "rate" in label
    bars = alt.Chart(df).mark_bar(color=COLORS["blue"], cornerRadiusEnd=4).encode(
        x=alt.X("value:Q", title=label, axis=alt.Axis(format="%" if is_rate else "d", tickMinStep=1)),
        y=alt.Y("category:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320)),
        tooltip=[alt.Tooltip("category:N", title=""), alt.Tooltip("value:Q", title=label, format=".0%" if is_rate else "d")],
    )
    text = bars.mark_text(align="left", dx=4, color="gray").encode(
        text=alt.Text("value:Q", format=".0%" if is_rate else "d"))
    st.altair_chart((bars + text).properties(height=alt.Step(28)), use_container_width=True)   # 28 px per bar


def render_chart(chart: dict, height: int = 220, title: bool = True):
    """Draw any tool chart payload. The type is inferred, so answers cached before charts had a 'type' still work."""
    if not chart:
        return
    if title and chart.get("title"):
        st.markdown(f"**{md_safe(chart['title'])}**")
    if "scores" in chart:
        show_anomaly_chart(chart, height=height)
    elif "series" in chart:
        show_signal_chart(chart, height=height)
    elif "categories" in chart:
        show_bar_chart(chart)


def show_signal_chart(chart: dict, height: int = 220):
    """One chart per unit, so temperatures and power are never on a shared axis."""
    by_unit = {}
    for sig, unit in chart["units"].items():
        by_unit.setdefault(unit, []).append(sig)
    palette = [COLORS["blue"], COLORS["orange"], COLORS["aqua"], COLORS["yellow"], COLORS["grey"]]
    for unit, sigs in by_unit.items():
        sigs = sorted(sigs)                                  # same order st.line_chart uses for colours
        st.caption(unit)
        df = chart_frame(chart, {s.replace("_", " "): chart["series"][s] for s in sigs})
        st.line_chart(df, height=height, color=palette[:len(sigs)])
