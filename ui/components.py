"""Shared visual conventions and formatting helpers."""
import math
import plotly.express as px
import streamlit as st

RISK_COLORS = {"High Risk": "#C24146", "Medium Risk": "#B7791F", "Low Risk": "#278264"}


def number(value):
    return "N/A" if value is None or not math.isfinite(float(value)) else f"{value:,.0f}"


def percent(value):
    return "N/A" if value is None or not math.isfinite(float(value)) else f"{value:.2%}"


def kpis(items):
    for column, (label, value, caption) in zip(st.columns(len(items)), items):
        with column:
            with st.container(border=True):
                st.metric(label, value)
                st.caption(caption)


def bar_chart(data, x, y, *, risk=False, labels=None):
    figure = px.bar(data, x=x, y=y, color=x if risk else None,
                    color_discrete_map=RISK_COLORS if risk else None,
                    color_discrete_sequence=["#356BC4"], labels=labels,
                    category_orders={"risk_category": ["Low Risk", "Medium Risk", "High Risk"]})
    figure.update_layout(template="plotly_white", paper_bgcolor="rgba(0,0,0,0)",
                         plot_bgcolor="rgba(0,0,0,0)", font_color="#14243B",
                         showlegend=False, margin=dict(l=10, r=10, t=15, b=15), height=310)
    figure.update_yaxes(rangemode="tozero", gridcolor="#E2E8F0")
    return figure


def notice(title, message):
    # Operational notices use neutral styling; risk colors are reserved for risk status.
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.write(message)
