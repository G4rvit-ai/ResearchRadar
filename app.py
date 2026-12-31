"""ResearchRadar Streamlit dashboard."""
import hashlib
import html
import json
import pickle

import pandas as pd
import plotly.express as px
import streamlit as st

from src.clustering import load_cluster_labels as load_verified_cluster_labels
from src.config import ARTIFACTS_DIR, MODELS_DIR, PROCESSED_DIR
from src.export import saved_papers_markdown
from src.highlighting import highlight_html, query_highlight_terms
from src.preprocessing import meaningful_terms
from src.rag_engine import answer_with_evidence
from src.search_engine import SearchEngine
from src.tfidf_engine import TfidfIndex
from src.topic_modeling import TopicModel


st.set_page_config(page_title="ResearchRadar", page_icon="📚", layout="wide")

CHART_COLORS = ["#7cb8ff", "#a78bfa", "#5eead4", "#fbbf24", "#f472b6", "#60a5fa", "#34d399", "#fb923c"]


def style_chart(figure):
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "DM Sans, Inter, sans-serif", "color": "#9fb0cc", "size": 13},
        margin={"l": 8, "r": 18, "t": 58, "b": 14},
        title={
            "font": {"family": "Space Grotesk, DM Sans, sans-serif", "size": 16, "color": "#edf3ff"},
            "x": 0.015,
            "xanchor": "left",
        },
        colorway=CHART_COLORS,
        bargap=0.36,
        showlegend=False,
        hoverlabel={
            "bgcolor": "#101a2d",
            "bordercolor": "rgba(148,163,184,.3)",
            "font": {"family": "DM Sans, sans-serif", "color": "#edf3ff", "size": 12},
        },
    )
    figure.update_xaxes(
        gridcolor="rgba(148,163,184,.07)",
        zerolinecolor="rgba(148,163,184,.1)",
        linecolor="rgba(148,163,184,.14)",
        automargin=True,
    )
    figure.update_yaxes(
        gridcolor="rgba(148,163,184,.07)",
        zerolinecolor="rgba(148,163,184,.1)",
        linecolor="rgba(148,163,184,.14)",
        automargin=True,
    )
    return figure


def bar_chart(frame, x, y, title, orientation="v", mode="single"):
    figure = px.bar(frame, x=x, y=y, orientation=orientation, title=title)
    if mode == "gradient":
        values = frame[x if orientation == "h" else y]
        figure.update_traces(
            marker={
                "color": values,
                "colorscale": [[0, "#27436e"], [0.5, "#7cb8ff"], [1, "#a78bfa"]],
                "line": {"width": 0},
            }
        )
    elif mode == "cycle":
        figure.update_traces(
            marker={
                "color": [CHART_COLORS[i % len(CHART_COLORS)] for i in range(len(frame))],
                "line": {"width": 0},
            }
        )
    else:
        figure.update_traces(marker={"color": "#7cb8ff", "line": {"width": 0}})
    return style_chart(figure)


def show_chart(figure):
    st.plotly_chart(figure, use_container_width=True, config={"displayModeBar": False})


def artifact_signature():
    paths = [
        PROCESSED_DIR / "papers.parquet",
        MODELS_DIR / "tfidf" / "tfidf.npz",
        MODELS_DIR / "tfidf" / "vectorizer.joblib",
        MODELS_DIR / "lda" / "topic_model.joblib",
        MODELS_DIR / "clustering.joblib",
        ARTIFACTS_DIR / "metadata.json",
    ]
    signature = hashlib.sha256()
    for path in paths:
        if path.exists():
            stat = path.stat()
            signature.update(f"{path}:{stat.st_mtime_ns}:{stat.st_size}".encode("utf-8"))
        else:
            signature.update(f"{path}:missing".encode("utf-8"))
    return signature.hexdigest()


def inject_styles():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

        :root {
            --rr-bg: #070b14;
            --rr-ink: #edf3ff;
            --rr-muted: #9fb0cc;
            --rr-subtle: #6f82a1;
            --rr-panel: #111a2e;
            --rr-panel-2: #16233c;
            --rr-border: rgba(148, 163, 184, .15);
            --rr-border-strong: rgba(124, 184, 255, .32);
            --rr-blue: #7cb8ff;
            --rr-purple: #a78bfa;
            --rr-teal: #5eead4;
            --rr-rose: #f472b6;
            --rr-amber: #fbbf24;
            --rr-shadow: 0 20px 55px rgba(0, 0, 0, .32);
        }

        html, body, [class*="css"] {
            font-family: 'DM Sans', Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }
        html {
            scroll-behavior: smooth;
        }
        .stApp {
            color: var(--rr-ink);
            background:
                radial-gradient(900px 520px at 88% -12%, rgba(124, 184, 255, .10), transparent 62%),
                radial-gradient(760px 460px at 6% -6%, rgba(167, 139, 250, .08), transparent 58%),
                radial-gradient(700px 500px at 50% 115%, rgba(94, 234, 212, .05), transparent 60%),
                var(--rr-bg);
        }
        header[data-testid="stHeader"] {
            background: transparent;
        }
        [data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer {
            display: none !important;
        }
        h1, h2, h3, h4 {
            font-family: 'Space Grotesk', 'DM Sans', sans-serif !important;
            letter-spacing: -.03em;
        }
        [data-testid="stAppViewBlockContainer"] {
            max-width: 1480px;
            padding: 1.5rem clamp(1rem, 2.6vw, 2.6rem) 4rem !important;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(9, 15, 28, .98) 0%, rgba(12, 19, 35, .98) 100%);
            border-right: 1px solid var(--rr-border);
        }
        [data-testid="stSidebar"][aria-expanded="true"] {
            width: 268px !important;
            min-width: 268px !important;
        }
        [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
            padding: 1.15rem .95rem 1.4rem;
        }
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
            color: var(--rr-subtle);
            font-size: .65rem;
            font-weight: 700;
            letter-spacing: .16em;
            text-transform: uppercase;
        }
        [data-testid="stSidebar"] [role="radiogroup"] {
            gap: .22rem;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label {
            display: flex;
            align-items: center;
            width: 100%;
            margin: 0;
            padding: .52rem .68rem;
            border-radius: 11px;
            border: 1px solid transparent;
            cursor: pointer;
            transition: background .16s ease, border-color .16s ease, box-shadow .16s ease;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label:hover {
            background: rgba(124, 184, 255, .07);
            border-color: rgba(124, 184, 255, .14);
        }
        [data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {
            display: none;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label [data-testid="stMarkdownContainer"] p {
            color: #c2d0e6;
            font-size: .86rem;
            font-weight: 500;
            line-height: 1.25;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
            background: linear-gradient(100deg, rgba(96, 165, 250, .22), rgba(139, 92, 246, .15));
            border-color: rgba(124, 184, 255, .32);
            box-shadow: inset 2px 0 0 0 var(--rr-blue), 0 8px 20px rgba(0, 0, 0, .16);
        }
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) [data-testid="stMarkdownContainer"] p {
            color: #f4f8ff;
            font-weight: 600;
        }
        [data-testid="stSidebar"] hr {
            border-color: var(--rr-border);
            margin: 1rem 0;
        }

        .rr-brand {
            display: flex;
            align-items: center;
            gap: .7rem;
            margin: .15rem 0 1rem;
        }
        .rr-brand-mark {
            display: grid;
            place-items: center;
            width: 40px;
            height: 40px;
            flex: 0 0 40px;
            border-radius: 12px;
            background: linear-gradient(135deg, #60a5fa 0%, #8b5cf6 55%, #5eead4 100%);
            box-shadow: 0 10px 24px rgba(99, 102, 241, .34);
        }
        .rr-brand-name {
            font: 700 1.04rem 'Space Grotesk', sans-serif;
            color: var(--rr-ink);
            letter-spacing: -.02em;
        }
        .rr-brand-subtitle {
            color: var(--rr-muted);
            font-size: .69rem;
            margin-top: .1rem;
        }
        .rr-side-panel {
            padding: .82rem .85rem;
            margin: .7rem 0 1rem;
            border: 1px solid var(--rr-border);
            border-radius: 14px;
            background: linear-gradient(150deg, rgba(23, 37, 62, .72), rgba(13, 21, 37, .72));
        }
        .rr-side-panel-title {
            color: var(--rr-subtle);
            font-size: .62rem;
            font-weight: 700;
            letter-spacing: .15em;
            text-transform: uppercase;
            margin-bottom: .45rem;
        }
        .rr-side-stat {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: .5rem;
            padding: .23rem 0;
            color: var(--rr-muted);
            font-size: .74rem;
        }
        .rr-side-stat strong {
            color: #e7efff;
            font-family: 'Space Grotesk', sans-serif;
            font-size: .8rem;
        }
        .rr-side-footer {
            margin-top: 1rem;
            padding-top: .8rem;
            border-top: 1px solid var(--rr-border);
            color: var(--rr-subtle);
            font-size: .68rem;
            line-height: 1.65;
        }
        .rr-side-footer span {
            color: var(--rr-teal);
        }

        .rr-hero {
            position: relative;
            overflow: hidden;
            padding: clamp(1.8rem, 4vw, 3.2rem);
            margin: 0 0 1.6rem;
            border: 1px solid rgba(124, 184, 255, .18);
            border-radius: 26px;
            background:
                radial-gradient(560px 290px at 88% 6%, rgba(167, 139, 250, .28), transparent 62%),
                radial-gradient(480px 280px at 10% 110%, rgba(94, 234, 212, .13), transparent 58%),
                linear-gradient(120deg, #0e1d38 0%, #131a33 55%, #1b1940 100%);
            box-shadow: 0 28px 70px rgba(0, 0, 0, .35);
            animation: rr-rise .35s ease both;
        }
        .rr-hero::after {
            content: '';
            position: absolute;
            inset: 0;
            background-image:
                linear-gradient(rgba(255, 255, 255, .035) 1px, transparent 1px),
                linear-gradient(90deg, rgba(255, 255, 255, .035) 1px, transparent 1px);
            background-size: 44px 44px;
            -webkit-mask-image: radial-gradient(circle at 82% 18%, black, transparent 70%);
            mask-image: radial-gradient(circle at 82% 18%, black, transparent 70%);
            pointer-events: none;
            opacity: .65;
        }
        .rr-hero > * {
            position: relative;
            z-index: 1;
        }
        .rr-eyebrow {
            color: var(--rr-teal);
            font-size: .72rem;
            font-weight: 700;
            letter-spacing: .15em;
            text-transform: uppercase;
            margin-bottom: .8rem;
        }
        .rr-hero h1 {
            color: #f5f9ff;
            font-size: clamp(2rem, 4.8vw, 3.9rem);
            line-height: 1.03;
            margin: 0;
            max-width: 780px;
        }
        .rr-grad {
            display: inline-block;
            background: linear-gradient(100deg, #9cc9ff 0%, #c4b5fd 45%, #7ee9da 100%);
            -webkit-background-clip: text;
            background-clip: text;
            color: transparent;
        }
        .rr-hero p {
            color: #b8c8e2;
            font-size: clamp(.92rem, 1.4vw, 1.03rem);
            line-height: 1.7;
            max-width: 660px;
            margin: 1.1rem 0 0;
        }
        .rr-chip-row {
            display: flex;
            flex-wrap: wrap;
            gap: .5rem;
            margin-top: 1.35rem;
        }
        .rr-chip {
            padding: .38rem .72rem;
            color: #dbe7fb;
            background: rgba(255, 255, 255, .06);
            border: 1px solid rgba(255, 255, 255, .11);
            border-radius: 999px;
            font-size: .75rem;
            font-weight: 500;
            backdrop-filter: blur(6px);
        }

        .rr-page-head {
            position: relative;
            overflow: hidden;
            padding: clamp(1.25rem, 2.6vw, 2rem) clamp(1.3rem, 2.8vw, 2.2rem);
            margin: 0 0 1.4rem;
            border: 1px solid var(--rr-border);
            border-radius: 22px;
            background:
                radial-gradient(480px 220px at 94% -10%, rgba(124, 184, 255, .16), transparent 65%),
                radial-gradient(420px 220px at 6% 120%, rgba(167, 139, 250, .12), transparent 62%),
                linear-gradient(120deg, rgba(18, 31, 54, .92), rgba(15, 21, 41, .94));
            box-shadow: var(--rr-shadow);
            animation: rr-rise .3s ease both;
        }
        .rr-page-head-inner {
            display: flex;
            align-items: flex-start;
            gap: 1rem;
            position: relative;
            z-index: 1;
        }
        .rr-page-icon {
            flex: 0 0 46px;
            width: 46px;
            height: 46px;
            display: grid;
            place-items: center;
            border-radius: 14px;
            font-size: 1.18rem;
            color: #d5e7ff;
            background: linear-gradient(145deg, rgba(124, 184, 255, .2), rgba(167, 139, 250, .14));
            border: 1px solid rgba(124, 184, 255, .24);
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, .08);
        }
        .rr-page-kicker {
            color: var(--rr-teal);
            font-size: .67rem;
            font-weight: 700;
            letter-spacing: .15em;
            text-transform: uppercase;
            margin-bottom: .38rem;
        }
        .rr-page-title {
            color: #f3f8ff;
            font: 700 clamp(1.55rem, 3vw, 2.25rem) 'Space Grotesk', sans-serif;
            line-height: 1.08;
            letter-spacing: -.03em;
            margin: 0;
        }
        .rr-page-copy {
            color: var(--rr-muted);
            font-size: .9rem;
            line-height: 1.65;
            margin: .5rem 0 0;
            max-width: 760px;
        }

        .rr-section {
            margin: 1.8rem 0 .95rem;
        }
        .rr-section-kicker {
            color: var(--rr-blue);
            font-size: .67rem;
            font-weight: 700;
            letter-spacing: .15em;
            text-transform: uppercase;
            margin-bottom: .25rem;
        }
        .rr-section-title {
            color: var(--rr-ink);
            font: 700 clamp(1.12rem, 2vw, 1.32rem) 'Space Grotesk', sans-serif;
            letter-spacing: -.025em;
            margin: 0;
        }
        .rr-section-copy {
            color: var(--rr-muted);
            font-size: .86rem;
            line-height: 1.6;
            margin: .3rem 0 0;
        }
        .rr-subhead {
            color: var(--rr-ink);
            font: 700 1.05rem 'Space Grotesk', sans-serif;
            letter-spacing: -.02em;
            margin: 1.35rem 0 .65rem;
        }

        .rr-card {
            height: 100%;
            padding: 1.15rem 1.2rem;
            border: 1px solid var(--rr-border);
            border-radius: 17px;
            background: linear-gradient(150deg, rgba(20, 32, 54, .92), rgba(12, 19, 34, .94));
            box-shadow: 0 12px 30px rgba(0, 0, 0, .16);
            transition: transform .18s ease, border-color .18s ease, box-shadow .18s ease;
        }
        .rr-card:hover {
            transform: translateY(-2px);
            border-color: rgba(124, 184, 255, .26);
            box-shadow: 0 18px 40px rgba(0, 0, 0, .24);
        }
        .rr-card-icon {
            width: 36px;
            height: 36px;
            display: grid;
            place-items: center;
            margin-bottom: .8rem;
            border-radius: 10px;
            border: 1px solid rgba(124, 184, 255, .2);
            background: rgba(124, 184, 255, .09);
            color: var(--rr-blue);
            font: 700 .78rem 'Space Grotesk', sans-serif;
        }
        .rr-card-title {
            color: var(--rr-ink);
            font: 600 1rem 'Space Grotesk', sans-serif;
            margin-bottom: .4rem;
        }
        .rr-card-copy {
            color: var(--rr-muted);
            font-size: .85rem;
            line-height: 1.6;
        }
        .rr-note {
            display: flex;
            gap: .65rem;
            padding: .78rem .95rem;
            margin-bottom: 1rem;
            border: 1px solid rgba(124, 184, 255, .18);
            border-radius: 14px;
            background: rgba(124, 184, 255, .055);
            color: #b4c8e6;
            font-size: .84rem;
            line-height: 1.55;
        }
        .rr-note-icon {
            color: var(--rr-blue);
            font-weight: 700;
            flex: 0 0 auto;
        }
        .rr-empty {
            padding: 2rem 1.4rem;
            text-align: center;
            border: 1px dashed rgba(148, 163, 184, .24);
            border-radius: 18px;
            background: rgba(255, 255, 255, .015);
        }
        .rr-empty-icon {
            font-size: 1.6rem;
            margin-bottom: .6rem;
        }
        .rr-empty-title {
            color: var(--rr-ink);
            font: 600 1rem 'Space Grotesk', sans-serif;
            margin-bottom: .35rem;
        }
        .rr-empty-copy {
            color: var(--rr-muted);
            font-size: .85rem;
            line-height: 1.6;
            max-width: 520px;
            margin: 0 auto;
        }

        .rr-term-cloud {
            display: flex;
            flex-wrap: wrap;
            gap: .45rem;
            margin: .55rem 0 1.2rem;
        }
        .rr-term {
            padding: .3rem .62rem;
            border-radius: 999px;
            border: 1px solid rgba(124, 184, 255, .14);
            background: rgba(124, 184, 255, .07);
            color: #cfe0f8;
            font-size: .77rem;
        }
        .rr-results-bar {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: .5rem;
            margin: .9rem 0 .8rem;
            color: var(--rr-muted);
            font-size: .84rem;
        }
        .rr-results-bar strong {
            color: var(--rr-ink);
            font-family: 'Space Grotesk', sans-serif;
        }

        [data-testid="stMetric"] {
            background: linear-gradient(150deg, rgba(20, 32, 54, .92), rgba(12, 19, 34, .94));
            border: 1px solid var(--rr-border);
            border-radius: 17px;
            padding: 1rem 1.12rem;
            box-shadow: 0 12px 30px rgba(0, 0, 0, .16);
        }
        [data-testid="stMetricLabel"] p {
            color: var(--rr-muted);
            font-size: .7rem;
            font-weight: 600;
            letter-spacing: .06em;
            text-transform: uppercase;
        }
        [data-testid="stMetricValue"] {
            color: var(--rr-ink);
            font-family: 'Space Grotesk', sans-serif;
            font-weight: 700;
        }

        [data-testid="stVerticalBlockBorderWrapper"]:has(.rr-result-title) {
            border: 1px solid var(--rr-border) !important;
            border-radius: 18px !important;
            padding: 1.05rem 1.15rem !important;
            background: linear-gradient(150deg, rgba(19, 31, 52, .92), rgba(11, 18, 32, .94)) !important;
            box-shadow: 0 10px 26px rgba(0, 0, 0, .14);
            transition: border-color .16s ease, box-shadow .16s ease;
            animation: rr-rise .3s ease both;
        }
        [data-testid="stVerticalBlockBorderWrapper"]:has(.rr-result-title):hover {
            border-color: rgba(124, 184, 255, .26) !important;
            box-shadow: 0 16px 36px rgba(0, 0, 0, .22);
        }
        .rr-result-title {
            color: #edf3ff;
            font: 600 1.03rem/1.4 'Space Grotesk', sans-serif;
            letter-spacing: -.015em;
        }
        .rr-result-meta {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: .4rem;
            margin-top: .5rem;
        }
        .rr-badge {
            display: inline-flex;
            align-items: center;
            gap: .3rem;
            padding: .18rem .55rem;
            border: 1px solid var(--rr-border);
            border-radius: 999px;
            background: rgba(255, 255, 255, .035);
            color: var(--rr-muted);
            font-size: .69rem;
            font-weight: 600;
            line-height: 1.35;
        }
        .rr-badge-score {
            color: #9ff3e5;
            background: rgba(94, 234, 212, .09);
            border-color: rgba(94, 234, 212, .22);
        }
        .rr-badge-topic {
            color: #cdbcff;
            background: rgba(167, 139, 250, .1);
            border-color: rgba(167, 139, 250, .22);
        }
        .rr-badge-dot {
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background: currentColor;
        }
        .rr-result-abstract {
            color: #b9c7dd;
            font-size: .89rem;
            line-height: 1.68;
            margin: .65rem 0 .7rem;
        }
        .rr-keyword-row {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: .35rem;
            margin: .1rem 0 .35rem;
        }
        .rr-keyword-label {
            color: var(--rr-subtle);
            font-size: .65rem;
            font-weight: 700;
            letter-spacing: .12em;
            text-transform: uppercase;
            margin-right: .15rem;
        }
        .rr-keyword {
            padding: .18rem .52rem;
            border-radius: 999px;
            border: 1px solid rgba(124, 184, 255, .13);
            background: rgba(124, 184, 255, .075);
            color: #c9dcf7;
            font-size: .7rem;
            line-height: 1.45;
        }
        .rr-highlight {
            background: linear-gradient(180deg, transparent 18%, rgba(124, 184, 255, .32) 18%);
            color: #f4f8ff;
            border-radius: 3px;
            padding: 0 .06rem;
        }
        .rr-rec-label {
            color: var(--rr-subtle);
            font-size: .65rem;
            font-weight: 700;
            letter-spacing: .12em;
            text-transform: uppercase;
            margin: .2rem 0 .5rem;
        }
        .rr-rec-list {
            display: flex;
            flex-direction: column;
            gap: .4rem;
        }
        .rr-rec {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: 1rem;
            padding: .52rem .7rem;
            border: 1px solid var(--rr-border);
            border-radius: 10px;
            background: rgba(255, 255, 255, .022);
            color: #cbd8ec;
            font-size: .83rem;
            line-height: 1.45;
        }
        .rr-rec-score {
            color: var(--rr-teal);
            font-weight: 700;
            font-size: .74rem;
            white-space: nowrap;
        }

        .rr-evidence-list {
            display: flex;
            flex-direction: column;
            gap: .65rem;
            margin: .4rem 0 .9rem;
        }
        .rr-evidence {
            position: relative;
            padding: .85rem 1rem .85rem 1.15rem;
            border: 1px solid var(--rr-border);
            border-radius: 14px;
            background: linear-gradient(120deg, rgba(124, 184, 255, .07), rgba(167, 139, 250, .045));
            color: #d5e1f4;
            font-size: .9rem;
            line-height: 1.65;
        }
        .rr-evidence::before {
            content: '';
            position: absolute;
            left: 0;
            top: 12px;
            bottom: 12px;
            width: 3px;
            border-radius: 3px;
            background: linear-gradient(180deg, var(--rr-blue), var(--rr-purple));
        }
        .rr-cite {
            display: inline-flex;
            align-items: center;
            gap: .22rem;
            margin-left: .3rem;
            padding: .1rem .42rem;
            border: 1px solid rgba(94, 234, 212, .22);
            border-radius: 6px;
            background: rgba(94, 234, 212, .09);
            color: #99f6e4;
            font-size: .67rem;
            font-weight: 700;
            white-space: nowrap;
        }

        .stButton > button, .stDownloadButton > button, div[data-testid="stFormSubmitButton"] > button {
            border-radius: 11px;
            border: 1px solid rgba(124, 184, 255, .24);
            background: rgba(124, 184, 255, .08);
            color: #dce9ff;
            font-weight: 600;
            transition: border-color .16s ease, background .16s ease, transform .16s ease, box-shadow .16s ease;
        }
        .stButton > button:hover, .stDownloadButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {
            border-color: rgba(124, 184, 255, .5);
            background: rgba(124, 184, 255, .16);
            color: #ffffff;
            transform: translateY(-1px);
        }
        .stButton > button:focus-visible, .stDownloadButton > button:focus-visible, div[data-testid="stFormSubmitButton"] > button:focus-visible {
            outline: 2px solid rgba(124, 184, 255, .7);
            outline-offset: 2px;
        }
        div[data-testid="stFormSubmitButton"] > button {
            background: linear-gradient(135deg, #3b82f6 0%, #7c3aed 100%);
            border-color: transparent;
            color: #ffffff;
            box-shadow: 0 10px 24px rgba(59, 130, 246, .24);
        }
        div[data-testid="stFormSubmitButton"] > button:hover {
            background: linear-gradient(135deg, #4f90ff 0%, #8b5cf6 100%);
            box-shadow: 0 14px 30px rgba(99, 102, 241, .32);
        }

        div[data-testid="stForm"] {
            border: 1px solid var(--rr-border);
            border-radius: 18px;
            padding: 1.15rem 1.2rem 1.25rem;
            background: linear-gradient(150deg, rgba(19, 31, 52, .92), rgba(11, 18, 32, .94));
            box-shadow: 0 12px 32px rgba(0, 0, 0, .16);
        }
        div[data-testid="stExpander"] {
            border: 1px solid var(--rr-border) !important;
            border-radius: 12px !important;
            background: rgba(255, 255, 255, .02) !important;
        }
        div[data-testid="stExpander"] summary {
            color: #b9c9e2;
            font-size: .83rem;
        }
        div[data-testid="stExpander"] summary:hover {
            color: #ffffff;
        }
        div[data-testid="stTextInput"] input {
            color: var(--rr-ink) !important;
            font-size: .92rem !important;
        }
        div[data-baseweb="input"], div[data-baseweb="base-input"] {
            background: rgba(8, 14, 27, .82) !important;
            border-color: var(--rr-border) !important;
            border-radius: 12px !important;
        }
        div[data-baseweb="input"]:focus-within {
            border-color: rgba(124, 184, 255, .62) !important;
            box-shadow: 0 0 0 3px rgba(124, 184, 255, .11) !important;
        }
        div[data-baseweb="select"] > div {
            background: rgba(8, 14, 27, .82) !important;
            border-color: var(--rr-border) !important;
            border-radius: 11px !important;
        }
        div[data-testid="stAlert"] {
            border-radius: 14px;
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid var(--rr-border);
            border-radius: 14px;
            overflow: hidden;
        }
        .stSlider label, .stSelectbox label, .stTextInput label, .stToggle label {
            color: var(--rr-muted);
        }
        ::-webkit-scrollbar {
            width: 9px;
            height: 9px;
        }
        ::-webkit-scrollbar-track {
            background: transparent;
        }
        ::-webkit-scrollbar-thumb {
            background: rgba(148, 163, 184, .22);
            border-radius: 999px;
        }
        ::-webkit-scrollbar-thumb:hover {
            background: rgba(148, 163, 184, .36);
        }

        @keyframes rr-rise {
            from { opacity: 0; transform: translateY(6px); }
            to { opacity: 1; transform: translateY(0); }
        }
        @media (max-width: 960px) {
            [data-testid="stSidebar"][aria-expanded="true"] {
                width: 242px !important;
                min-width: 242px !important;
            }
            .rr-hero {
                padding: 1.55rem 1.35rem;
                border-radius: 20px;
            }
            .rr-hero h1 {
                font-size: clamp(1.85rem, 5.4vw, 2.8rem);
            }
            .rr-page-head {
                padding: 1.15rem 1.15rem;
                border-radius: 18px;
            }
            .rr-page-head-inner {
                gap: .75rem;
            }
            .rr-page-icon {
                flex-basis: 40px;
                width: 40px;
                height: 40px;
                font-size: 1.02rem;
                border-radius: 12px;
            }
        }
        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                animation: none !important;
                transition: none !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_engine(artifact_signature):
    papers_path = PROCESSED_DIR / "papers.parquet"
    tfidf_matrix_path = MODELS_DIR / "tfidf" / "tfidf.npz"
    tfidf_vectorizer_path = MODELS_DIR / "tfidf" / "vectorizer.joblib"
    if not papers_path.exists() or not tfidf_matrix_path.exists() or not tfidf_vectorizer_path.exists():
        return None
    papers = pd.read_parquet(papers_path)
    index = TfidfIndex.load(MODELS_DIR / "tfidf")
    metadata_path = ARTIFACTS_DIR / "metadata.json"
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            raise RuntimeError("Build metadata is missing or corrupt. Rebuild artifacts with scripts/build_models.py.") from exc
        if metadata.get("paper_count") != len(papers):
            raise RuntimeError(
                "Processed papers and build metadata contain different row counts. "
                "Rebuild artifacts with scripts/build_models.py."
            )
        if metadata.get("vector_shape") != [index.matrix.shape[0], index.matrix.shape[1]]:
            raise RuntimeError(
                "TF-IDF index and build metadata are inconsistent. "
                "Rebuild artifacts with scripts/build_models.py."
            )
        fingerprint = hashlib.sha256()
        for paper_id, title, abstract in papers[["paper_id", "title", "abstract"]].itertuples(index=False, name=None):
            fingerprint.update(f"{paper_id}\0{title}\0{abstract}\0".encode("utf-8"))
        if metadata.get("corpus_fingerprint") and metadata["corpus_fingerprint"] != fingerprint.hexdigest():
            raise RuntimeError(
                "Processed papers do not match the model build fingerprint. "
                "Rebuild artifacts with scripts/build_models.py."
            )
    if len(papers) != index.matrix.shape[0]:
        raise RuntimeError(
            "Processed papers and TF-IDF index contain different numbers of rows. "
            "Rebuild artifacts with scripts/build_models.py."
        )
    topic_model = TopicModel.load(MODELS_DIR / "lda") if (MODELS_DIR / "lda" / "topic_model.joblib").exists() else None
    if topic_model is not None and len(topic_model.assignments) > len(papers):
        raise RuntimeError(
            "The LDA artifact contains more assignments than the processed papers. "
            "Rebuild artifacts with scripts/build_models.py."
        )
    return SearchEngine(papers, index, topic_model)


@st.cache_data
def load_cluster_labels(artifact_signature):
    cluster_path = MODELS_DIR / "clustering.joblib"
    if not cluster_path.exists():
        return None
    import joblib
    try:
        metadata = json.loads((ARTIFACTS_DIR / "metadata.json").read_text(encoding="utf-8"))
        fingerprint = metadata.get("corpus_fingerprint")
        if not fingerprint:
            return None
        labels = load_verified_cluster_labels(cluster_path, fingerprint)
        if labels is None or len(labels) != metadata.get("paper_count"):
            return None
        return labels
    except (OSError, EOFError, ValueError, KeyError, pickle.UnpicklingError,
            AttributeError, ImportError, TypeError):
        return None


@st.cache_data
def load_corpus_terms(artifact_signature, limit):
    papers_path = PROCESSED_DIR / "papers.parquet"
    if not papers_path.exists():
        return []
    corpus = pd.read_parquet(papers_path, columns=["abstract"])
    return meaningful_terms(corpus["abstract"], limit)


def result_for_row(engine, row_index):
    """Build a paper result while tolerating a resource cached by an older app version."""
    if hasattr(engine, "result_for_row"):
        return engine.result_for_row(row_index)
    paper = engine.papers.iloc[row_index]
    return engine._result(row_index, paper, 0.0)


def keyword_association_counts(results, keyword):
    counts = {}
    normalized_keyword = keyword.lower()
    for result in results:
        for term in result["keywords"]:
            if normalized_keyword in term.lower():
                counts[term] = counts.get(term, 0) + 1
    return counts


def page_header(icon, kicker, title, copy):
    st.markdown(
        f"""
        <div class="rr-page-head">
            <div class="rr-page-head-inner">
                <div class="rr-page-icon">{html.escape(str(icon))}</div>
                <div>
                    <div class="rr-page-kicker">{html.escape(str(kicker))}</div>
                    <h1 class="rr-page-title">{html.escape(str(title))}</h1>
                    <p class="rr-page-copy">{html.escape(str(copy))}</p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(kicker, title, copy=None):
    copy_html = f"<p class='rr-section-copy'>{html.escape(str(copy))}</p>" if copy else ""
    st.markdown(
        f"""
        <div class="rr-section">
            <div class="rr-section-kicker">{html.escape(str(kicker))}</div>
            <h2 class="rr-section-title">{html.escape(str(title))}</h2>
            {copy_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def subhead(title):
    st.markdown(f"<div class='rr-subhead'>{html.escape(str(title))}</div>", unsafe_allow_html=True)


def render_note(text):
    st.markdown(
        f"<div class='rr-note'><span class='rr-note-icon'>◈</span><span>{html.escape(str(text))}</span></div>",
        unsafe_allow_html=True,
    )


def render_empty(icon, title, copy):
    st.markdown(
        f"""
        <div class="rr-empty">
            <div class="rr-empty-icon">{html.escape(str(icon))}</div>
            <div class="rr-empty-title">{html.escape(str(title))}</div>
            <div class="rr-empty-copy">{html.escape(str(copy))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_term_cloud(terms):
    if not terms:
        return
    maximum = max(count for _, count in terms) or 1
    minimum = min(count for _, count in terms)
    chips = []
    for term, count in terms:
        span = maximum - minimum
        scale = (count - minimum) / span if span else 0.5
        size = 0.74 + scale * 0.22
        padding = 0.24 + scale * 0.14
        chips.append(
            f"<span class='rr-term' style='font-size:{size:.2f}rem;padding:{padding:.2f}rem .7rem;' "
            f"title='{count} documents'>{html.escape(str(term))}</span>"
        )
    st.markdown(f"<div class='rr-term-cloud'>{''.join(chips)}</div>", unsafe_allow_html=True)


def render_keyword_chips(keywords, label="Keywords"):
    chips = "".join(f"<span class='rr-keyword'>{html.escape(str(term))}</span>" for term in keywords)
    if not chips:
        chips = "<span class='rr-keyword'>—</span>"
    st.markdown(
        f"<div class='rr-keyword-row'><span class='rr-keyword-label'>{html.escape(label)}</span>{chips}</div>",
        unsafe_allow_html=True,
    )


def render_result(result, engine, terms=None):
    with st.container(border=True):
        saved = result["paper_id"] in st.session_state["saved_papers"]
        header_col, action_col = st.columns([12, 1])
        with action_col:
            if st.button("★" if saved else "☆", key=f"save-{result['paper_id']}",
                         help="Remove from saved papers" if saved else "Save this paper"):
                if saved:
                    st.session_state["saved_papers"].discard(result["paper_id"])
                else:
                    st.session_state["saved_papers"].add(result["paper_id"])
                st.rerun()
        score = float(result.get("score", 0.0))
        badges = []
        if score > 0:
            badges.append(
                f"<span class='rr-badge rr-badge-score'><span class='rr-badge-dot'></span>"
                f"{score:.3f} relevance</span>"
            )
        if result["topic_id"] is not None:
            badges.append(f"<span class='rr-badge rr-badge-topic'>Topic {result['topic_id']}</span>")
        if not badges:
            badges.append("<span class='rr-badge'>Indexed paper</span>")
        with header_col:
            st.markdown(
                f"<div class='rr-result-title'>{highlight_html(result['title'], terms)}</div>"
                f"<div class='rr-result-meta'>{''.join(badges)}</div>",
                unsafe_allow_html=True,
            )
        st.markdown(
            f"<div class='rr-result-abstract'>{highlight_html(result['abstract'], terms, max_length=500)}</div>",
            unsafe_allow_html=True,
        )
        render_keyword_chips(result.get("keywords") or [])
        with st.expander("Full abstract and similar papers"):
            st.write(result["abstract"])
            recommendations = engine.recommendations(result["row_index"], 5)
            if recommendations:
                rec_html = "".join(
                    f"<div class='rr-rec'><span>{html.escape(str(item['title']))}</span>"
                    f"<span class='rr-rec-score'>{item['score']:.3f}</span></div>"
                    for item in recommendations
                )
                st.markdown(
                    f"<div class='rr-rec-label'>Similar papers</div>"
                    f"<div class='rr-rec-list'>{rec_html}</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.caption("No sufficiently similar papers were found.")


def render_sidebar(papers, engine, topics):
    st.sidebar.markdown(
        """
        <div class="rr-brand">
            <div class="rr-brand-mark">
                <svg width="22" height="22" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                    <circle cx="12" cy="12" r="8.4" stroke="white" stroke-width="1.5" opacity=".5"/>
                    <circle cx="12" cy="12" r="4.4" stroke="white" stroke-width="1.55" opacity=".82"/>
                    <path d="M12 12L18.4 5.6" stroke="white" stroke-width="1.8" stroke-linecap="round"/>
                    <circle cx="12" cy="12" r="1.55" fill="white"/>
                    <circle cx="17.4" cy="8.1" r="1.35" fill="#5eead4"/>
                </svg>
            </div>
            <div>
                <div class="rr-brand-name">ResearchRadar</div>
                <div class="rr-brand-subtitle">Topic intelligence platform</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.markdown(
        f"""
        <div class="rr-side-panel">
            <div class="rr-side-panel-title">Corpus</div>
            <div class="rr-side-stat"><span>Dataset</span><strong>ML-ArXiv</strong></div>
            <div class="rr-side-stat"><span>Papers indexed</span><strong>{len(papers):,}</strong></div>
            <div class="rr-side-stat"><span>Search features</span><strong>{engine.index.matrix.shape[1]:,}</strong></div>
            <div class="rr-side-stat"><span>Topics</span><strong>{len(topics):,}</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    page = st.sidebar.radio(
        "WORKSPACE",
        ["⌂  Home", "✧  RAG Assistant", "⌕  Research Search", "◈  Topic Explorer",
         "✦  Keyword Explorer", "▦  Research Analytics",
         f"★  Saved Papers ({len(st.session_state['saved_papers'])})", "ⓘ  About"],
        label_visibility="visible",
    )
    st.sidebar.markdown(
        """
        <div class="rr-side-footer">
            <span>●</span> Local-first &amp; offline<br>
            TF-IDF · LDA · Extractive RAG<br>
            No API keys, no generated claims.
        </div>
        """,
        unsafe_allow_html=True,
    )
    return page.split("  ", 1)[1]


def render_home(engine, papers, topics):
    st.markdown(
        """
        <div class="rr-hero">
            <div class="rr-eyebrow">Research discovery · powered by transparent NLP</div>
            <h1>Find the <span class="rr-grad">ideas</span><br>behind the papers.</h1>
            <p>ResearchRadar helps you navigate machine-learning literature with transparent,
            traditional NLP methods you can understand, inspect, and reproduce.</p>
            <div class="rr-chip-row">
                <span class="rr-chip">TF-IDF retrieval</span>
                <span class="rr-chip">Cosine similarity</span>
                <span class="rr-chip">LDA topic modelling</span>
                <span class="rr-chip">Keyword intelligence</span>
                <span class="rr-chip">Extractive RAG</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    section_header("Corpus overview", "A live view of the research collection",
                   "A bounded, processed slice of ML-ArXiv-Papers ready for local exploration.")
    metric_columns = st.columns(3)
    metric_columns[0].metric("Processed papers", f"{len(papers):,}")
    metric_columns[1].metric("Discovered topics", len(topics))
    metric_columns[2].metric("TF-IDF features", f"{engine.index.matrix.shape[1]:,}")

    section_header("How it works", "From question to evidence in three steps")
    workflow = st.columns(3)
    for column, step, title, copy in zip(
        workflow,
        ["01", "02", "03"],
        ["Search", "Understand", "Explore"],
        [
            "Your query is normalized and compared against sparse, title-boosted paper vectors.",
            "LDA surfaces recurring topic vocabulary across the research collection.",
            "Open a paper to inspect keyword signals and discover cosine-similar publications.",
        ],
    ):
        with column:
            st.markdown(
                f"<div class='rr-card'><div class='rr-card-icon'>{step}</div>"
                f"<div class='rr-card-title'>{title}</div><div class='rr-card-copy'>{copy}</div></div>",
                unsafe_allow_html=True,
            )

    if topics:
        section_header("Topic landscape", "How the collection clusters into research themes")
        topic_frame = pd.DataFrame(topics)
        figure = bar_chart(topic_frame, x="topic_id", y="paper_count",
                           title="Papers assigned to each LDA topic", mode="cycle")
        figure.update_xaxes(dtick=1)
        show_chart(figure)
        if len(engine.topic_model.assignments) < len(papers):
            st.caption(
                f"Topic counts are based on the {len(engine.topic_model.assignments):,}-paper "
                "LDA training subset; search covers all processed papers."
            )

    section_header("Corpus signals", "The vocabulary that anchors the corpus")
    common_terms = load_corpus_terms(artifact_signature(), 25)
    render_term_cloud(common_terms)
    term_frame = pd.DataFrame(common_terms, columns=["term", "document_count"]).head(15)
    show_chart(bar_chart(term_frame, x="document_count", y="term", orientation="h",
                         title="Most common terms across the corpus", mode="gradient"))


def render_rag(engine):
    page_header("✧", "Retrieval-augmented generation", "Research RAG Assistant",
                "Ask a research question. ResearchRadar retrieves relevant papers, ranks abstract "
                "sentences as evidence, and cites each excerpt back to its source paper.")
    render_note("This is extractive RAG: answers quote source sentences and do not invent a generated "
                "summary. Relevance scores are cosine-similarity signals, not probabilities.")
    with st.form("rag_question_form"):
        question = st.text_input(
            "Research question",
            placeholder="What approaches use transformers for medical image classification?",
        )
        rag_controls = st.columns(3)
        paper_count = rag_controls[0].selectbox("Papers to retrieve", [3, 5, 8], index=1)
        evidence_count = rag_controls[1].selectbox("Evidence sentences", [3, 5, 8], index=1)
        max_per_paper = rag_controls[2].selectbox("Max sentences per paper", [1, 2, 3], index=1)
        submitted = st.form_submit_button("Retrieve evidence", use_container_width=True)
    if submitted:
        st.session_state["rag_result"] = answer_with_evidence(
            engine, question, paper_count, evidence_count, max_per_paper
        )
    rag_result = st.session_state.get("rag_result")
    if rag_result:
        if not rag_result["evidence"]:
            render_empty("⌕", "No matching evidence was found",
                         "Try a broader question or different technical terms.")
        else:
            coverage_col, matched_col = st.columns(2)
            coverage_col.metric("Query term coverage", f"{rag_result.get('coverage', 0.0):.0%}")
            matched_terms = rag_result.get("matched_terms", [])
            query_terms = rag_result.get("query_terms", [])
            matched_col.metric("Matched query terms", f"{len(matched_terms)}/{len(query_terms)}")
            if matched_terms:
                st.caption("Matched query terms present in the selected evidence: "
                           + ", ".join(matched_terms))
            subhead("Evidence-based answer")
            evidence_terms = query_highlight_terms(rag_result.get("question", ""))
            evidence_html = "".join(
                f"<div class='rr-evidence'>{highlight_html(item['text'], evidence_terms)} "
                f"<span class='rr-cite'>[{item['citation']} · match {item['evidence_score']:.3f}]</span></div>"
                for item in rag_result["evidence"]
            )
            st.markdown(f"<div class='rr-evidence-list'>{evidence_html}</div>", unsafe_allow_html=True)
            subhead("Retrieved sources")
            for source_number, source in enumerate(rag_result["sources"], start=1):
                with st.expander(f"[{source_number}] {source['title']}"):
                    st.caption(f"Paper relevance: {source['score']:.3f} cosine similarity")
                    st.write(source["abstract"])


def render_search(engine, papers, topics):
    page_header("⌕", "Transparent retrieval", "Research Paper Search",
                "Search by research question, method, application area, or technical concept. "
                "Every result shows its relevance score, topic, and corpus-weighted keywords.")
    query = st.text_input("Describe a research question or enter keywords",
                          placeholder="e.g. deep learning for medical image classification",
                          label_visibility="collapsed")
    controls = st.columns([1.2, 1.5, 2]) if topics else st.columns([1.2, 2])
    top_k = controls[0].selectbox("Results", [5, 10, 20], index=1)
    min_score = controls[1].slider("Minimum relevance", 0.0, 1.0, 0.0, 0.05)
    selected_topic = None
    if topics:
        topic_labels = {None: "All topics"}
        for topic in topics:
            topic_labels[topic["topic_id"]] = (
                f"Topic {topic['topic_id']} · " + ", ".join(topic["keywords"][:3])
            )
        selected_topic = controls[2].selectbox(
            "Topic filter", [None] + [topic["topic_id"] for topic in topics],
            format_func=lambda value: topic_labels[value],
        )
        if (engine.topic_model is not None
                and len(engine.topic_model.assignments) < len(papers)):
            st.caption(
                f"Topic filtering applies to the {len(engine.topic_model.assignments):,} papers "
                "with LDA assignments; leave it on All topics to search every processed paper."
            )
    use_expansion = st.toggle(
        "Expand query with related terms from top results",
        value=False,
        help="Pseudo-relevance feedback: add strong terms from the highest-scoring papers, then re-rank.",
    )
    if query:
        results, expanded_terms = engine.search_explained(
            query, top_k, topic_id=selected_topic, expand=use_expansion
        )
        if expanded_terms:
            st.caption("Query expansion added related terms: " + ", ".join(expanded_terms))
        results = [result for result in results if result["score"] >= min_score]
        st.markdown(
            f"<div class='rr-results-bar'><span>Found <strong>{len(results)}</strong> ranked results</span></div>",
            unsafe_allow_html=True,
        )
        if not results:
            render_empty("⌕", "No lexical matches were found",
                         "Try broader terms, disable the minimum relevance filter, or rephrase the query.")
        else:
            highlight_terms = query_highlight_terms(query)
            for result in results:
                render_result(result, engine, highlight_terms)
    else:
        render_empty("⌕", "Start with a research question",
                     "Try a method, an application area, or a technical concept. "
                     "For example: deep learning for medical image classification.")


def render_topics(engine, papers, topics):
    page_header("◈", "Latent Dirichlet Allocation", "Topic Explorer",
                "Inspect the vocabulary behind each discovered theme and browse representative "
                "papers assigned to it.")
    if not topics:
        render_empty("◈", "Topic artifacts were not generated",
                     "Build the LDA artifacts with scripts/build_models.py.")
        return
    selected = st.selectbox(
        "Topic", range(len(topics)),
        format_func=lambda i: f"Topic {i} · " + ", ".join(topics[i]["keywords"][:4]),
    )
    topic = topics[selected]
    assigned_total = len(engine.topic_model.assignments) or 1
    share = topic["paper_count"] / assigned_total
    metric_columns = st.columns(2)
    metric_columns[0].metric("Papers in topic", topic["paper_count"])
    metric_columns[1].metric("Share of assigned papers", f"{share:.1%}")
    render_keyword_chips(topic["keywords"], label="Topic keywords")
    if len(engine.topic_model.assignments) < len(papers):
        st.caption("This topic's paper list is limited to the LDA training subset.")
    keyword_frame = pd.DataFrame(engine.topic_model.topic_keywords(selected, 10),
                                 columns=["term", "weight"])
    show_chart(bar_chart(keyword_frame.sort_values("weight"), x="weight", y="term",
                         orientation="h", title=f"Topic {selected} keywords", mode="gradient"))
    rows = engine.papers.iloc[:len(engine.topic_model.assignments)]
    topic_rows = rows[engine.topic_model.assignments == selected]
    section_header("Representative papers", f"First {min(10, len(topic_rows))} papers in Topic {selected}")
    for row_index, paper in topic_rows.head(10).iterrows():
        with st.expander(paper.title):
            st.write(paper.abstract)
            result = result_for_row(engine, row_index)
            render_keyword_chips(result["keywords"])


def render_keywords(engine, papers):
    page_header("✦", "Concept lens", "Keyword Explorer",
                "Trace how a term connects to papers and nearby concepts, then dive into the "
                "highest-signal results.")
    keyword = st.text_input("Keyword", placeholder="Try transformer, reinforcement learning, or anomaly detection")
    if keyword:
        results = engine.search(keyword, 10)
        st.markdown(
            f"<div class='rr-results-bar'><span>Top papers associated with "
            f"<strong>{html.escape(keyword)}</strong></span></div>",
            unsafe_allow_html=True,
        )
        if results:
            association_counts = keyword_association_counts(results, keyword)
            term_frame = pd.DataFrame(
                [(term, count) for term, count in association_counts.items()],
                columns=["term", "papers"],
            )
            if not term_frame.empty:
                show_chart(bar_chart(term_frame.sort_values("papers"), x="papers", y="term",
                                     orientation="h", title="Keyword associations in top results",
                                     mode="gradient"))
            highlight_terms = query_highlight_terms(keyword)
            for result in results:
                render_result(result, engine, highlight_terms)
        else:
            render_empty("✦", "No papers matched that keyword",
                         "Try a shorter term or a related technical phrase.")
    else:
        render_empty("✦", "Explore a concept",
                     "Enter a keyword above to see the papers that use it and the terms that travel with it.")


def render_analytics(engine, papers, topics):
    page_header("▦", "Corpus diagnostics", "Research Analytics",
                "Compare topic sizes, inspect the most frequent corpus terms, and review the "
                "optional MiniBatch K-Means experiment.")
    labels = load_cluster_labels(artifact_signature())
    metric_columns = st.columns(4 if labels is not None else 3)
    metric_columns[0].metric("Processed papers", f"{len(papers):,}")
    metric_columns[1].metric("LDA topics", len(topics))
    metric_columns[2].metric("TF-IDF features", f"{engine.index.matrix.shape[1]:,}")
    if labels is not None:
        metric_columns[3].metric("K-Means clusters", len(set(labels.tolist())))
    if topics:
        section_header("Topic distribution", "Papers assigned to each LDA topic")
        frame = pd.DataFrame(topics)
        figure = bar_chart(frame, x="topic_id", y="paper_count", title="Topic distribution", mode="cycle")
        figure.update_xaxes(dtick=1)
        show_chart(figure)
        display_frame = pd.DataFrame([
            {"Topic": topic["topic_id"], "Papers": topic["paper_count"],
             "Keywords": ", ".join(topic["keywords"][:8])}
            for topic in topics
        ])
        st.dataframe(display_frame, use_container_width=True, hide_index=True)
    section_header("Corpus terms", "Most frequent terms across the corpus")
    common_terms = load_corpus_terms(artifact_signature(), 20)
    show_chart(bar_chart(pd.DataFrame(common_terms, columns=["term", "document_count"]),
                         x="document_count", y="term", orientation="h",
                         title="Most frequent terms across the corpus", mode="gradient"))
    if labels is None and (MODELS_DIR / "clustering.joblib").exists():
        st.warning("Clustering artifact is stale or unreadable. Rebuild it with `python scripts/build_clusters.py`.")
    if labels is not None:
        section_header("Optional K-Means experiment", "MiniBatch K-Means cluster distribution")
        cluster_frame = pd.DataFrame({"cluster": labels}).value_counts().reset_index(name="paper_count")
        show_chart(bar_chart(cluster_frame, x="cluster", y="paper_count",
                             title="MiniBatch K-Means cluster distribution", mode="cycle"))


def render_saved(engine, papers):
    page_header("★", "Your session reading list", "Saved Papers",
                "A private session reading list for papers you want to revisit. "
                "Export it as CSV or Markdown before you close the session.")
    saved_rows = engine.papers[engine.papers["paper_id"].isin(st.session_state["saved_papers"])]
    if saved_rows.empty:
        render_empty("☆", "No saved papers yet",
                     "Use the ☆ button on any search result to build your reading list.")
        return
    st.markdown(
        f"<div class='rr-results-bar'><span><strong>{len(saved_rows)}</strong> saved paper(s)</span></div>",
        unsafe_allow_html=True,
    )
    export_columns = st.columns(3)
    export_columns[0].download_button(
        "Download CSV",
        data=saved_rows.to_csv(index=False).encode("utf-8"),
        file_name="researchradar_saved_papers.csv",
        mime="text/csv",
    )
    export_columns[1].download_button(
        "Download Markdown",
        data=saved_papers_markdown(saved_rows),
        file_name="researchradar_saved_papers.md",
        mime="text/markdown",
    )
    if export_columns[2].button("Clear saved papers"):
        st.session_state["saved_papers"].clear()
        st.rerun()
    for row_index, paper in saved_rows.iterrows():
        render_result(result_for_row(engine, row_index), engine)


def render_about():
    page_header("ⓘ", "Methodology and attribution", "About ResearchRadar",
                "A reproducible, local-first tour of traditional NLP techniques for discovering "
                "academic literature.")
    method_cards = [
        ("TF-IDF", "Term weighting", "Measures how important a term is to one document relative to the corpus, with sparse unigram/bigram features and configurable title boosting."),
        ("∡", "Cosine similarity", "Compares the direction of sparse document and query vectors without constructing a corpus-wide pairwise matrix."),
        ("◈", "LDA topics", "Discovers probabilistic groups of co-occurring terms. Topic fitting is bounded to a configurable subset for laptop-friendly builds."),
        ("✦", "Corpus-aware keywords", "Each paper's strongest weighted unigram TF-IDF terms from its saved index row, filtered for stopwords and generic research verbs."),
        ("↗", "Query expansion", "Pseudo-relevance feedback adds strong terms from the highest-scoring papers to the query, then re-ranks and lists the added terms."),
        ("✧", "Extractive RAG", "Retrieves papers, ranks their original abstract sentences as evidence, diversifies sources, and reports query-term coverage. No LLM, API key, or external text transmission."),
    ]
    for start in range(0, len(method_cards), 2):
        columns = st.columns(2)
        for column, (icon, title, copy) in zip(columns, method_cards[start:start + 2]):
            with column:
                st.markdown(
                    f"<div class='rr-card'><div class='rr-card-icon'>{html.escape(icon)}</div>"
                    f"<div class='rr-card-title'>{html.escape(title)}</div>"
                    f"<div class='rr-card-copy'>{html.escape(copy)}</div></div>",
                    unsafe_allow_html=True,
                )
    section_header("Attribution and limitations", "About the dataset")
    st.markdown(
        "The source is the [ML-ArXiv-Papers dataset](https://huggingface.co/datasets/CShorten/ML-ArXiv-Papers). "
        "The documented fields are title and abstract, so this app intentionally does not invent authors, "
        "dates, citations, or paper links. Search is lexical and may miss semantically related wording."
    )


def render_setup_screen(title, message, error=None):
    st.markdown(
        """
        <div class="rr-brand" style="margin-top:.5rem;">
            <div class="rr-brand-mark">
                <svg width="22" height="22" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                    <circle cx="12" cy="12" r="8.4" stroke="white" stroke-width="1.5" opacity=".5"/>
                    <circle cx="12" cy="12" r="4.4" stroke="white" stroke-width="1.55" opacity=".82"/>
                    <path d="M12 12L18.4 5.6" stroke="white" stroke-width="1.8" stroke-linecap="round"/>
                    <circle cx="12" cy="12" r="1.55" fill="white"/>
                </svg>
            </div>
            <div>
                <div class="rr-brand-name">ResearchRadar</div>
                <div class="rr-brand-subtitle">Topic intelligence platform</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.error(title)
    if error:
        st.caption(str(error))
    st.write(message)


def main():
    inject_styles()
    st.session_state.setdefault("saved_papers", set())
    try:
        engine = load_engine(artifact_signature())
        topics = (
            engine.topic_model.topic_summary()
            if engine is not None and engine.topic_model is not None
            and engine.topic_model.assignments is not None
            else []
        )
    except (OSError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError,
            AttributeError, ImportError, KeyError, TypeError) as exc:
        render_setup_screen("Model artifacts are unavailable or inconsistent.",
                            "Rebuild the artifacts with the commands below.", error=exc)
        st.code("python scripts/build_models.py --max-documents 10000 --lda-documents 5000 --topics 10 --max-features 40000 --assign-all-topics")
        st.code("python scripts/build_clusters.py --clusters 10")
        return
    if engine is None:
        render_setup_screen(
            "No local model artifacts found.",
            "Build them first with `python scripts/build_models.py --max-documents 5000`.",
        )
        st.code("python -m pip install -r requirements.txt\npython scripts/build_models.py --max-documents 5000\nstreamlit run app.py")
        return
    papers = engine.papers
    page = render_sidebar(papers, engine, topics)
    if page == "Home":
        render_home(engine, papers, topics)
    elif page == "RAG Assistant":
        render_rag(engine)
    elif page == "Research Search":
        render_search(engine, papers, topics)
    elif page == "Topic Explorer":
        render_topics(engine, papers, topics)
    elif page == "Keyword Explorer":
        render_keywords(engine, papers)
    elif page == "Research Analytics":
        render_analytics(engine, papers, topics)
    elif page.startswith("Saved Papers"):
        render_saved(engine, papers)
    else:
        render_about()


if __name__ == "__main__":
    main()
