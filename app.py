import io
import json
import os
import numpy as np
import pandas as pd
import onnxruntime as ort
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfiltfilt, find_peaks

st.set_page_config(page_title="ECG Sensor Classifier", layout="wide")

FS, PRE, LEN = 360, 90, 200
T_MS = (np.arange(LEN) - PRE) / FS * 1000          # ms; the annotated beat is at 0
NAVY, TEAL, SLATE = "#14243A", "#2463C5", "#D9894B"
CRIMSON, AMBER, EMERALD = "#C2412D", "#7A64B0", "#2E8B64"
C_BASE, C_AUG = "#D9894B", "#2463C5"                 # model colours: clean-trained orange, noise-trained blue
GRID_MAJOR, GRID_MINOR = "#EFD9C4", "#F8EDE1"
LEVELS = np.round(np.arange(0, 1.0001, 0.05), 2)
MAX_SECONDS = 60
SRC_DEMO, SRC_BENCH, SRC_UP = "Try the demo", "Pick a patient", "Upload your own file"
NOISE_CLEAN, NOISE_MILD = 0.033, 0.050               # heuristic per-beat noise-index cutoffs

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;450;500;600;700&family=Newsreader:opsz,wght@6..72,400;6..72,500;6..72,600&family=JetBrains+Mono:wght@400;500;600&display=swap');
:root { --bg:#F8F8F5; --ink:#14243A; --text:#3A4A60; --muted:#687385; --blue:#2463C5; --orange:#D9894B; --line:#E2E5E9; --soft:#F0F1EE;
        --serif: Newsreader, "Iowan Old Style", Georgia, "Times New Roman", serif;
        --mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
html, body, .stApp, .stApp p, .stApp label, .stApp li, .stApp td, .stApp th, .stApp input, .stApp textarea, .stApp button {
    font-family: Inter, -apple-system, "Segoe UI", Roboto, system-ui, sans-serif; }
.stApp { background: var(--bg); color: var(--ink); }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 3rem; padding-bottom: 2rem; padding-left: 2.2rem; padding-right: 2.2rem; max-width: 1320px; }
.stApp p, .stApp li { font-size: .92rem; line-height: 1.6; color: var(--text); }
.stApp [data-testid="stCaptionContainer"] { color: var(--muted); font-size: .78rem; line-height: 1.5; }
h1, h2, h3, h4 { color: var(--ink); letter-spacing: -.01em; }

/* ---- top notice, brand, navigation */
.notice { font-size: .7rem; color: var(--muted); border-bottom: 1px solid var(--line); padding: 0 0 7px; display:flex; gap:10px; align-items:center; }
.notice b { color: #A8601F; font-weight: 600; letter-spacing:.05em; font-size:.66rem; }
.brandrow { display:flex; align-items:center; gap:11px; padding: 14px 0 8px; }
.brandrow .mark { width:30px; height:30px; border-radius:6px; background: var(--ink); display:flex; align-items:center; justify-content:center; }
.brandrow .name { font-family: var(--serif); font-size: 1.28rem; font-weight: 500; color: var(--ink); line-height:1.05; letter-spacing:-.01em; }
.brandrow .tag { font-size:.68rem; color: var(--muted); letter-spacing:.02em; }
.st-key-pagenav { padding-top: 10px; }
.st-key-pagenav div[role="radiogroup"] { gap: 4px; justify-content: flex-end; flex-wrap: wrap; }
.st-key-pagenav label[data-baseweb="radio"] { padding: 7px 14px; margin: 0; border-radius: 999px; cursor: pointer; border:1px solid transparent; }
.st-key-pagenav label[data-baseweb="radio"] > div:first-child { display: none; }
.st-key-pagenav label[data-baseweb="radio"]:nth-of-type(2)::after { font: 600 .56rem/1 'JetBrains Mono',monospace; letter-spacing:.08em; margin-left:8px; padding:3px 5px; border-radius:4px; color:#687385; background:rgba(20,36,58,.07); }
.st-key-pagenav label[data-baseweb="radio"]:nth-of-type(2)::after { content:"INTERACTIVE"; color:#fff; background:#2463C5; }
.st-key-pagenav label[data-baseweb="radio"]:has(input:checked)::after { opacity:.85; }
.st-key-pagenav label[data-baseweb="radio"] p { font-size: .86rem; color: var(--muted); font-weight: 500; }
.st-key-pagenav label[data-baseweb="radio"]:hover { background: #EEEFEA; }
.st-key-pagenav label[data-baseweb="radio"]:hover p { color: var(--ink); }
.st-key-pagenav label[data-baseweb="radio"]:has(input:checked) { background: var(--ink); }
.st-key-pagenav label[data-baseweb="radio"]:has(input:checked) p { color: #fff; font-weight: 600; }
.st-key-pagenav label[data-baseweb="radio"]:has(input:focus-visible) { outline: 2px solid var(--blue); outline-offset: 2px; }
.navrule { border-top: 1px solid var(--line); margin: 6px 0 22px; }
/* secondary switches (views, stages) */
.st-key-viewsw div[role="radiogroup"], .st-key-stage div[role="radiogroup"] { gap: 0; flex-wrap: wrap; }
.st-key-viewsw label[data-baseweb="radio"], .st-key-stage label[data-baseweb="radio"] { padding: 6px 14px; border: 1px solid #D3D8DE; margin-right: -1px; background:#fff; }
.st-key-viewsw label[data-baseweb="radio"] > div:first-child, .st-key-stage label[data-baseweb="radio"] > div:first-child { display: none; }
.st-key-viewsw label[data-baseweb="radio"] p, .st-key-stage label[data-baseweb="radio"] p { font-size: .8rem; color: var(--muted); }
.st-key-viewsw label[data-baseweb="radio"]:has(input:checked), .st-key-stage label[data-baseweb="radio"]:has(input:checked) { background: var(--blue); border-color: var(--blue); }
.st-key-viewsw label[data-baseweb="radio"]:has(input:checked) p, .st-key-stage label[data-baseweb="radio"]:has(input:checked) p { color: #fff; font-weight: 600; }

/* ---- type scale */
.h-page { font-family: var(--serif); font-size: 1.9rem; line-height: 1.15; font-weight: 500; color: var(--ink); letter-spacing: -.015em; margin: 0 0 6px; }
.lede { font-size: .98rem; color: var(--text); line-height: 1.6; margin-bottom: 12px; }
.h-sec { font-size: 1.02rem; font-weight: 600; color: var(--ink); margin: 4px 0 2px; letter-spacing: -.005em; }
.sub { font-size: .8rem; color: var(--muted); margin-bottom: 10px; }
.eyebrow { font-size: .68rem; letter-spacing: .1em; text-transform: uppercase; color: var(--muted); font-weight: 600; }
.take { border-left: 3px solid var(--orange); background:#F3EFE8; padding: 9px 14px; font-size: .88rem; color: var(--ink); margin: 10px 0 6px; border-radius: 0 4px 4px 0; line-height:1.55; }
.fine { font-size: .76rem; color: var(--muted); line-height: 1.55; }
.rule { border-top: 1px solid var(--line); margin: 20px 0 0; }
.mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }
.dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:6px; }

/* ---- landing (editorial) */
.sec-label { font-family: var(--mono); font-size:.72rem; letter-spacing:.14em; text-transform:uppercase; color: var(--orange); font-weight:500; margin: 0 0 12px; }
.sec-title { font-family: var(--serif); font-size: 2.3rem; line-height: 1.12; font-weight: 500; color: var(--ink); letter-spacing: -.02em; margin: 0 0 16px; max-width: 880px; }
.sec-body { font-size: 1.02rem; line-height: 1.7; color: var(--text); max-width: 700px; margin-bottom: 12px; }
.sec-body b { color: var(--ink); font-weight: 600; }
.divider { border-top: 1px solid var(--line); margin: 64px 0 40px; }
.hero-title { font-family: var(--serif); font-size: 5.4rem; line-height: 1.0; font-weight: 500; color: var(--ink); letter-spacing: -.03em; margin: 8px 0 20px; }
.hero-title em { color: var(--blue); font-style: italic; }
.hero-tag { font-size: 1.18rem; line-height: 1.5; color: var(--ink); max-width: 560px; margin-bottom: 12px; }
.hero-sub { font-size: .98rem; line-height: 1.65; color: var(--muted); max-width: 560px; margin-bottom: 18px; }
.pull { font-family: var(--serif); font-size: 1.7rem; line-height: 1.3; color: var(--ink); border-left: 3px solid var(--orange); padding: 2px 0 2px 20px; margin: 10px 0 18px; max-width: 820px; font-weight:400; font-style: italic; }
.figrow { display:flex; flex-wrap:wrap; gap:0; margin: 16px 0 6px; border-top:1px solid var(--line); border-bottom:1px solid var(--line); }
.fig { flex:1 1 200px; padding: 14px 20px 14px 0; }
.fig + .fig { border-left:1px solid var(--line); padding-left: 20px; }
.fig .n { font-family: var(--mono); font-variant-numeric: tabular-nums; font-size: 1.9rem; font-weight: 500; color: var(--ink); line-height:1.1; }
.fig .n .arrow { color: var(--muted); font-size:1.2rem; margin: 0 6px; }
.fig .l { font-size:.78rem; color: var(--muted); margin-top:4px; line-height:1.45; }
.cap { font-size:.76rem; color: var(--muted); line-height:1.5; margin-top:4px; }
.term { border-bottom: 1px dotted var(--muted); cursor: help; color: var(--ink); }
.model-h { display:flex; align-items:center; gap:8px; font-family: var(--serif); font-size: 1.5rem; color: var(--ink); font-weight:500; margin-bottom:4px; }
.batch { display:flex; gap:4px; margin: 10px 0 6px; flex-wrap:wrap; }
.batch span { width:26px; height:26px; border-radius:4px; background:#fff; border:1px solid #CBD2DA; display:inline-block; position:relative; }
.batch span.n { background:#FBEFE3; border-color: #E8B98A; }
.batch span.n::after { content:"~"; position:absolute; inset:0; text-align:center; line-height:24px; color:#B66A28; font-weight:700; }
.split { display:flex; height:30px; border-radius:4px; overflow:hidden; border:1px solid var(--line); margin:8px 0 4px; }
.split div { display:flex; align-items:center; justify-content:center; font-family:var(--mono); font-size:.72rem; color:#fff; }
.cmpl { width:100%; border-collapse:collapse; font-size:.88rem; }
.cmpl td { padding:10px 12px 10px 0; border-bottom:1px solid var(--line); vertical-align:top; }
.cmpl td:first-child { width:26%; color:var(--muted); font-size:.74rem; text-transform:uppercase; letter-spacing:.07em; font-weight:600; padding-top:12px; }
.arch { box-shadow:0 8px 30px rgba(20,36,58,.06); background:#fff; border:1px solid #E2E5E9; border-radius:14px; padding:26px 28px 22px; margin: 8px 0 18px; }
.arch h3 { font-family:'Newsreader',serif; font-size:1.9rem; font-weight:600; color:#14243A; margin:0 0 4px; }
.arch .sub { color:#687385; font-size:.9rem; margin-bottom:22px; }
.arch .flow { display:flex; align-items:center; gap:0; overflow-x:auto; padding-bottom:6px; }
.arch .node { flex:0 0 auto; text-align:center; width:118px; }
.arch .bar { margin:0 auto 10px; width:56px; border-radius:8px; display:flex; align-items:center; justify-content:center; font:600 .8rem 'JetBrains Mono',monospace; color:#fff; }
.arch .nm { font-weight:600; font-size:.86rem; color:#14243A; }
.arch .ds { font-size:.74rem; color:#687385; line-height:1.4; margin-top:2px; }
.arch .ln { flex:1 1 18px; min-width:18px; height:2px; background:linear-gradient(90deg,#CBD2DA,#9AA4B2); position:relative; }
.arch .ln::after { content:""; position:absolute; right:-1px; top:-4px; border-left:7px solid #9AA4B2; border-top:5px solid transparent; border-bottom:5px solid transparent; }
.arch .chips { display:flex; gap:10px; flex-wrap:wrap; margin-top:20px; padding-top:16px; border-top:1px solid #EEF0F3; }
.arch .chip { background:#F3F5F8; border-radius:999px; padding:6px 14px; font-size:.8rem; color:#14243A; } .arch .chip b { font-family:'JetBrains Mono',monospace; }
.howto { font-size:.83rem; line-height:1.55; color:#3A4A60; background:rgba(36,99,197,.06); border-left:3px solid #2463C5; border-radius:0 8px 8px 0; padding:9px 14px; margin:6px 0 8px; }
.bridge { margin-top:34px; font:600 .72rem 'JetBrains Mono',monospace; letter-spacing:.08em; text-transform:uppercase; color:#687385; text-align:right; }
.bridge span { color:#2463C5; font-size:1rem; margin-left:4px; }
.gstrip { display:grid; grid-template-columns:repeat(3,1fr); gap:0; margin:14px 0 8px; border:1px solid #E2E5E9; border-radius:12px; background:#fff; overflow:hidden; }
.gstrip > div { padding:14px 18px; border-right:1px solid #E2E5E9; }
.gstrip > div:last-child { border-right:0; }
.gstrip small { font:600 .62rem 'JetBrains Mono',monospace; letter-spacing:.09em; text-transform:uppercase; color:#2463C5; display:block; margin-bottom:5px; }
.gstrip p { margin:0; font-size:.9rem; line-height:1.5; color:#14243A; }
.mgloss { display:grid; grid-template-columns:repeat(3,1fr); gap:8px 24px; margin:6px 0 14px; }
.mgloss div { font-size:.82rem; line-height:1.5; color:#3A4A60; } .mgloss b { color:#14243A; }
.steps3 { display:flex; gap:8px; flex-wrap:wrap; margin-top:10px; }
.steps3 span { font-size:.78rem; background:#fff; border:1px solid #E2E5E9; border-radius:999px; padding:5px 12px; color:#14243A; } .steps3 b { color:#2463C5; font-family:'JetBrains Mono',monospace; margin-right:5px; }
.vdesc { display:grid; grid-template-columns:1fr 1fr; gap:12px; margin:2px 0 10px; }
.vdesc div { font-size:.82rem; color:#687385; line-height:1.45; padding:8px 12px; border-radius:8px; border:1px solid transparent; }
.vdesc div.on { background:#F2F6FD; border-color:#BCD0EE; color:#14243A; }
.plain { display:grid; grid-template-columns:repeat(3,1fr); gap:14px; margin:0 0 18px; }
.plain > div { background:#fff; border:1px solid #E2E5E9; border-radius:12px; padding:16px 18px; }
.plain h4 { font-family:'Newsreader',serif; font-size:1.08rem; margin:0 0 6px; color:#14243A; }
.plain p { margin:0; font-size:.85rem; line-height:1.55; color:#3A4A60; }
@media (max-width:900px) { .gstrip, .mgloss, .plain, .vdesc { grid-template-columns:1fr; } .gstrip > div { border-right:0; border-bottom:1px solid #E2E5E9; } }
.cnn { display:flex; align-items:center; gap:6px; flex-wrap:wrap; margin: 6px 0; }
.cnn .blk { border:1px solid #CBD2DA; background:#fff; border-radius:5px; padding:8px 10px; text-align:center; font-size:.74rem; color:var(--text); line-height:1.35; }
.cnn .blk b { display:block; color:var(--ink); font-size:.8rem; }
.cnn .blk.in { background:#EEF3FB; border-color:#BCD0EE; } .cnn .blk.out { background:#FBEFE3; border-color:#E8B98A; }
.cnn .ar { color:#9AA4B2; }
.gloss { display:grid; grid-template-columns: repeat(3, 1fr); gap: 0 40px; }
.gloss > div { border-top:1px solid rgba(20,36,58,.15); padding: 12px 0 14px; }
.gloss dt { font-weight:600; color: var(--ink); font-size:.9rem; margin-bottom:2px; }
.gloss dd { margin:0; font-size:.82rem; color: var(--text); line-height:1.5; }
@media (max-width: 900px) { .gloss { grid-template-columns: 1fr; } }
.st-key-srcsw, .st-key-srcsw [data-testid="stRadio"], .st-key-srcsw [data-testid="stRadio"] > div, .st-key-srcsw [data-testid="stElementContainer"] { width:100% !important; max-width:100% !important; }
.st-key-srcsw div[role="radiogroup"] { max-width:100% !important; }
.st-key-srcsw div[role="radiogroup"] { display:grid; grid-template-columns: repeat(3, 1fr); gap: 12px; width:100%; }
.st-key-srcsw label[data-baseweb="radio"] { border:2px solid #D3D8DE; border-radius:12px; background:#fff; padding:14px 18px; margin:0; align-items:flex-start; }
.st-key-srcsw label[data-baseweb="radio"]:has(input:checked) { border-color:#2463C5; background:#F2F6FD; }
.st-key-srcsw label[data-baseweb="radio"] p { font-size:1.02rem; font-weight:600; color:#14243A; }
.pick-h { font-family:'Newsreader',serif; font-size:1.5rem; font-weight:600; color:#14243A; margin-bottom:2px; }
.pick-s { font-size:.9rem; color:#687385; margin-bottom:10px; }
[data-testid="stFileUploaderDropzone"] { border:2px dashed #2463C5 !important; background:#F2F6FD !important; padding:26px !important; border-radius:12px !important; }
.lim { display:flex; gap:48px; flex-wrap:wrap; }
.lim > div { flex:1 1 320px; }
.lim h4 { font-size:.72rem; letter-spacing:.12em; text-transform:uppercase; color: var(--muted); font-weight:600; border-bottom:1px solid var(--line); padding-bottom:8px; margin-bottom:6px; }
.lim ul { margin:0; padding-left:18px; } .lim li { font-size:.92rem; margin-bottom:8px; }
.st-key-land [data-testid="stPlotlyChart"] { background:#fff; border:1px solid var(--line); border-radius:4px; padding:6px 6px 0; }
.st-key-land .stButton button { border-radius: 999px; padding: .45rem 1.1rem; }

/* ---- flat stat rows */
.stats { display: flex; flex-wrap: wrap; margin: 2px 0 4px; }
.stat { flex: 1 1 130px; padding: 9px 14px 9px 0; margin-right: 14px; }
.stat + .stat { border-left: 1px solid var(--line); padding-left: 14px; }
.stat .k { font-size: .7rem; color: var(--muted); font-weight: 600; letter-spacing: .04em; text-transform: uppercase; }
.stat .v { font-family: var(--mono); font-variant-numeric: tabular-nums; font-size: 1.3rem; font-weight: 500; color: var(--ink); line-height: 1.25; }
.stat .v small { font-size: .72rem; color: var(--muted); font-weight: 500; margin-left: 5px; }
.stat .n { font-size: .72rem; color: var(--muted); line-height: 1.35; }
.big { font-family: var(--mono); font-variant-numeric: tabular-nums; font-size: 1.5rem; font-weight: 500; color: var(--ink); line-height: 1.1; }

/* ---- containers on working pages */
[data-testid="stVerticalBlockBorderWrapper"] { background: #fff; border-color: var(--line) !important; border-radius: 6px !important; box-shadow: none !important; }
[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stVerticalBlockBorderWrapper"] { background:#FCFCFA; }
[data-testid="stAlert"] { border-radius: 4px; box-shadow: none; }
[data-testid="stMetric"] { background: none; border: none; padding: 0; }
button[data-baseweb="tab"] { font-size: .86rem; font-weight: 550; }
.stButton button, .stDownloadButton button { border-radius: 4px; box-shadow: none; font-size: .85rem; border: 1px solid #CBD2DA; background:#fff; color: var(--ink); }
.stButton button[kind="primary"] { background: var(--ink); border-color: var(--ink); color: #fff; }
.stButton button[kind="primary"] p { color: #fff !important; }
.stButton button[kind="secondary"] p { color: var(--ink); }
.stButton button[kind="primary"]:hover { background: #1F3652; border-color: #1F3652; }
.stButton button:focus-visible { outline: 2px solid var(--blue); outline-offset: 2px; }

/* ---- tables */
table.dx { width: 100%; border-collapse: collapse; font-size: .84rem; }
table.dx th { text-align: left; font-size: .68rem; letter-spacing: .07em; text-transform: uppercase; color: var(--muted); font-weight: 600; padding: 6px 8px 6px 0; border-bottom: 1px solid #9AA4B2; white-space: nowrap; }
table.dx td { padding: 7px 8px 7px 0; border-bottom: 1px solid var(--line); vertical-align: top; }
table.dx td.n, table.dx th.n { text-align: right; font-family: var(--mono); font-variant-numeric: tabular-nums; padding-right: 14px; }
table.dx td.k { color: var(--ink); font-weight: 550; white-space: nowrap; }
table.dx td.k2 { color: var(--ink); font-weight: 550; width: 27%; }
table.dx td.w { color: var(--muted); font-size: .78rem; }
.q, .term { position:relative; }
.q:hover::after, .q:focus::after, .term:hover::after, .term:focus::after { content: attr(data-tip); position:absolute; left:50%; bottom:calc(100% + 8px); transform:translateX(-50%); width:260px; max-width:70vw; padding:9px 12px; background:#14243A; color:#fff; font:400 .78rem/1.45 Inter,system-ui,sans-serif; letter-spacing:0; text-transform:none; text-align:left; border-radius:8px; box-shadow:0 6px 20px rgba(20,36,58,.25); z-index:9999; white-space:normal; pointer-events:none; }
.term { border-bottom:1px dotted #2463C5; cursor:help; }
.q { display:inline-block; width:13px; height:13px; line-height:12px; text-align:center; border:1px solid #9AA4B2; border-radius:50%; font-size:9px; color:var(--muted); margin-left:5px; cursor:help; font-family:system-ui; font-weight:600; vertical-align: 1px; }
.q:hover { color: var(--blue); border-color: var(--blue); }
table.cmp { width:100%; border-collapse:collapse; font-size:.84rem; }
table.cmp th { font-size:.68rem; letter-spacing:.06em; text-transform:uppercase; color:var(--muted); font-weight:600; text-align:right; padding:4px 8px 6px; border-bottom:1px solid #9AA4B2; }
table.cmp th:first-child { text-align:left; padding-left:0; }
table.cmp td { padding:6px 8px; border-bottom:1px solid var(--line); text-align:right; font-family:var(--mono); font-variant-numeric:tabular-nums; font-size:.95rem; }
table.cmp td:first-child { text-align:left; padding-left:0; font-family:inherit; color:var(--ink); font-weight:550; font-size:.82rem; }
table.cmp td.hi { color:var(--blue); font-weight:600; }

/* ---- result chips */
.badge { display:inline-block; padding:0 6px; border-radius:3px; font-size:.68rem; font-weight:600; letter-spacing:.03em; border:1px solid; font-family: var(--mono); }
.b-abn { color:#B42318; background:#FEF3F2; border-color:#FECDCA; }
.b-norm { color:#166A45; background:#EDF7F1; border-color:#B7E0C8; }
.b-warn { color:#8A5A12; background:#FBF3E4; border-color:#EBD3A3; }
.b-neutral { color:#4B5568; background:#F0F1EE; border-color:#E2E5E9; }

/* ---- diagnostic summary */
.dsum .row { display:flex; justify-content:space-between; align-items:baseline; padding:7px 0; border-bottom:1px solid var(--line); gap:10px; }
.dsum .row .l { color: var(--muted); font-size:.78rem; }
.dsum .row .r { font-size:.84rem; text-align:right; }
.dsum .mhead { display:flex; align-items:center; justify-content:space-between; margin-top:2px; }
.dsum .mname { font-size:.78rem; font-weight:600; color: var(--ink); }
.dsum .mpct { font-family: var(--mono); font-size:1.7rem; font-weight:500; color: var(--ink); line-height:1.15; }
.bar { position:relative; height:6px; background:var(--soft); border-radius:3px; margin:6px 0 3px; }
.bar .fill { height:100%; border-radius:3px; }
.bar .tick { position:absolute; top:-3px; width:2px; height:12px; background:var(--ink); }
.dist { display:flex; height:12px; border-radius:6px; overflow:hidden; margin:6px 0 4px; background: var(--soft); }
.cm { border-collapse: collapse; font-size:.8rem; width:100%; text-align:center; }
.cm td, .cm th { border:1px solid var(--line); padding:7px 4px; }
.cm th { background:#FAFAF7; font-weight:600; color:var(--muted); font-size:.7rem; }
.cm td.num { font-family: var(--mono); font-weight:500; font-size:.95rem; }
.cm td small { display:block; font-size:.68rem; color:var(--muted); font-weight:450; font-family: inherit; }
.footer { font-size:.72rem; color: var(--muted); border-top:1px solid var(--line); margin-top:48px; padding-top:12px; line-height:1.6; }
@media (max-width: 760px) { .hero-title { font-size: 3rem; } .sec-title { font-size: 1.7rem; } .brandrow .tag { display:none; }
  .fig + .fig { border-left:none; padding-left:0; border-top:1px solid var(--line); } .stat + .stat { border-left:none; padding-left:0; } }
</style>
"""


# ================================================================== loading
@st.cache_resource
def load_models():
    p = ["CPUExecutionProvider"]
    return (ort.InferenceSession("model_baseline.onnx", providers=p),
            ort.InferenceSession("model_noise_aug.onnx", providers=p))


@st.cache_data
def load_data():
    d = np.load("demo_data.npz")
    with open("results.json") as f:
        r = json.load(f)
    return (d["beats"].astype(np.float32), d["labels"].astype(int),
            d["patients"].astype(str), r)


@st.cache_data
def load_scores():
    """Optional full test-set scores exported from the training notebook."""
    if not os.path.exists("test_scores.npz"):
        return None
    d = np.load("test_scores.npz")
    return dict(y=d["labels"].astype(int), pat=d["patients"].astype(str),
                pb=d["p_base"].astype(float), pa=d["p_aug"].astype(float))


beats, labels, patients, R = load_data()
sess_base, sess_aug = load_models()
SC = load_scores()
THR_B, THR_A = R["threshold_baseline"], R["threshold_aug"]
nb, na = R["noise_baseline"], R["noise_aug"]
b0, a0 = nb["Gaussian noise"][0], na["Gaussian noise"][0]


def run(sess, X):
    """Probability that each beat is abnormal (0..1)."""
    X = np.asarray(X, dtype=np.float32).reshape(-1, 1, LEN)
    logit = sess.run(None, {"beat": X})[0].reshape(-1)
    return 1 / (1 + np.exp(-logit))


@st.cache_data
def all_probs():
    return run(sess_base, beats), run(sess_aug, beats)


P_BASE, P_AUG = all_probs()
WRONG_BASE = (P_BASE >= THR_B).astype(int) != labels
WRONG_AUG = (P_AUG >= THR_A).astype(int) != labels


def noise_index(b):
    """Heuristic: high-frequency residual relative to the beat's amplitude range."""
    b = np.asarray(b, dtype=float)
    return float(np.std(b - uniform_filter1d(b, 7)) / (np.ptp(b) + 1e-9))


def noise_class(ni):
    if ni < NOISE_CLEAN:
        return "Clean", "norm"
    if ni < NOISE_MILD:
        return "Mild noise", "warn"
    return "Noisy", "abn"


# ================================================================== noise tools
def add_noise(X, kind, level, rng):
    X = np.atleast_2d(X)
    if level == 0:
        return X.astype(np.float32).copy()
    if kind == NOISE_KINDS[0]:
        return (X + rng.normal(0, level, X.shape)).astype(np.float32)
    n = X.shape[0]
    freq = rng.uniform(0.3, 1.0, (n, 1))
    phase = rng.uniform(0, 2 * np.pi, (n, 1))
    t = (np.arange(X.shape[1]) / FS)[None, :]
    return (X + level * np.sin(2 * np.pi * freq * t + phase)).astype(np.float32)


NOISE_KINDS = ["Random static (Gaussian noise)", "Slow drift (baseline wander)"]


@st.cache_data
def sweep(beat, kind, draws=20):
    """% of noisy copies each model calls abnormal, at every noise level."""
    rng = np.random.default_rng(11)
    stack = np.concatenate([add_noise(np.repeat(beat[None], draws, 0), kind, lv, rng) for lv in LEVELS])
    pb = run(sess_base, stack).reshape(len(LEVELS), draws)
    pa = run(sess_aug, stack).reshape(len(LEVELS), draws)
    return (pb >= THR_B).mean(1) * 100, (pa >= THR_A).mean(1) * 100


# ================================================================== recordings (demo / upload)
def parse_numeric_table(raw_bytes):
    df = pd.read_csv(io.BytesIO(raw_bytes), header=None, sep=r"[,;\s]+", engine="python",
                     comment="#", encoding_errors="replace")
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna(axis=1, how="all").dropna(axis=0, how="all")
    return df.reset_index(drop=True)


def analyze_signal(x, fs, known_peaks=None):
    """Raw 1-lead signal -> filtered strip, detected beats, windows, quality report."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if fs != FS:
        n_new = int(len(x) * FS / fs)
        x = np.interp(np.linspace(0, len(x) - 1, n_new), np.arange(len(x)), x)
    x = x[: FS * MAX_SECONDS]
    if len(x) < FS * 3:
        raise ValueError("The recording is shorter than 3 seconds. Upload a longer segment.")
    if float(np.std(x)) < 1e-9:
        raise ValueError("The signal is flat (no variation), so there is nothing to analyze.")

    spec = np.abs(np.fft.rfft(x - x.mean())) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / FS)
    total = spec[freqs > 0.5].sum() + 1e-12
    hf_share = float(spec[freqs > 40].sum() / total)

    sos = butter(4, [0.5, 40.0], btype="band", fs=FS, output="sos")
    f = sosfiltfilt(sos, x)
    f = (f - f.mean()) / (f.std() + 1e-12)

    sign = 1.0 if np.percentile(f, 99.5) >= abs(np.percentile(f, 0.5)) else -1.0
    g = sign * f
    cand, _ = find_peaks(g, distance=int(0.25 * FS))
    peaks = np.array([], dtype=int)
    if len(cand) > 0:
        h = g[cand]
        peaks = cand[h >= 0.5 * np.percentile(h, 90)]
    if known_peaks is not None:
        peaks = np.asarray(known_peaks, dtype=int)
    peaks = peaks[(peaks - PRE >= 0) & (peaks + (LEN - PRE) <= len(f))]
    windows = (np.stack([f[p - PRE: p - PRE + LEN] for p in peaks]).astype(np.float32)
               if len(peaks) else np.zeros((0, LEN), np.float32))

    rr = np.diff(peaks) / FS if len(peaks) > 1 else np.array([])
    hr = float(60 / rr.mean()) if len(rr) else float("nan")
    sdnn = float(rr.std() * 1000) if len(rr) > 1 else float("nan")

    level, reasons = 0, []
    if len(peaks) < 3:
        level = 2
        reasons.append("fewer than 3 heartbeats detected")
    if hf_share > 0.25:
        level = max(level, 2)
        reasons.append("a lot of high-frequency noise")
    elif hf_share > 0.10:
        level = max(level, 1)
        reasons.append("some high-frequency noise")
    if len(rr) and (hr < 35 or hr > 200):
        level = max(level, 1)
        reasons.append("heart rate looks implausible (check sampling rate or lead)")
    return dict(signal=f, peaks=peaks, windows=windows, hr=hr, sdnn=sdnn, rr=rr,
                quality=["Good", "Fair", "Poor"][level], reasons=reasons,
                seconds=len(f) / FS, sign=sign)


def demo_recording():
    """20 real held-out beats joined end to end (14 normal, 6 abnormal, shuffled)."""
    rng = np.random.default_rng(3)
    normal = np.where(labels == 0)[0]
    abnormal = np.where(labels == 1)[0]
    pick = np.concatenate([rng.choice(normal, 14, replace=False), rng.choice(abnormal, 6, replace=False)])
    rng.shuffle(pick)
    return np.concatenate([beats[i] for i in pick]), labels[pick]


def sample_csv_bytes():
    sig, _ = demo_recording()
    return pd.DataFrame({"time_s": np.arange(len(sig)) / FS, "ecg": sig}).to_csv(index=False).encode()


# ================================================================== metrics
def conf_metrics(tn, fp, fn, tp, pr_auc=None, auroc=None):
    tot = tn + fp + fn + tp
    nan = float("nan")
    return dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                accuracy=(tp + tn) / tot if tot else nan,
                precision=tp / (tp + fp) if tp + fp else nan,
                sensitivity=tp / (tp + fn) if tp + fn else nan,
                specificity=tn / (tn + fp) if tn + fp else nan,
                f1=2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else nan,
                pr_auc=pr_auc, auroc=auroc)


def curves(y, s):
    """ROC + PR curves and AUROC from raw scores (numpy only)."""
    order = np.argsort(-s)
    ys = y[order]
    tps, fps = np.cumsum(ys), np.cumsum(1 - ys)
    P, N = ys.sum(), len(ys) - ys.sum()
    tpr, fpr = tps / P, fps / N
    prec = tps / np.maximum(tps + fps, 1)
    trap = getattr(np, "trapezoid", None) or np.trapz
    auroc = float(trap(np.r_[0, tpr], np.r_[0, fpr]))
    k = max(len(y) // 400, 1)
    return dict(fpr=np.r_[0, fpr[::k]], tpr=np.r_[0, tpr[::k]], rec=tpr[::k], prec=prec[::k], auroc=auroc)


@st.cache_data
def performance():
    """Test-set metrics for both models. Exact confusion counts either way; scores add AUROC and curves."""
    pp = pd.DataFrame(R["per_patient_baseline"])
    out = {"has_scores": SC is not None}
    if SC is not None:
        y = SC["y"]
        out["cm_b"] = conf_metrics(*_cm(y, SC["pb"] >= THR_B), pr_auc=b0["pr_auc"])
        out["cm_a"] = conf_metrics(*_cm(y, SC["pa"] >= THR_A), pr_auc=a0["pr_auc"])
        cb, ca = curves(y, SC["pb"]), curves(y, SC["pa"])
        out["cm_b"]["auroc"], out["cm_a"]["auroc"] = cb["auroc"], ca["auroc"]
        out["curves"] = (cb, ca)
        rows = []
        for p in sorted(set(SC["pat"])):
            m = SC["pat"] == p
            mb, ma = conf_metrics(*_cm(y[m], SC["pb"][m] >= THR_B)), conf_metrics(*_cm(y[m], SC["pa"][m] >= THR_A))
            rows.append(dict(patient=p, beats=int(m.sum()), abnormal=int(y[m].sum()),
                             sens_clean=mb["sensitivity"], sens_noise=ma["sensitivity"],
                             spec_clean=mb["specificity"], spec_noise=ma["specificity"],
                             missed_clean=mb["fn"], missed_noise=ma["fn"],
                             false_alarms_clean=mb["fp"], false_alarms_noise=ma["fp"]))
        out["per_patient"] = pd.DataFrame(rows)
        ths = np.round(np.arange(0.02, 0.99, 0.02), 2)
        sweep_rows = []
        for t in ths:
            for tag, s in (("clean", SC["pb"]), ("noise", SC["pa"])):
                c = conf_metrics(*_cm(y, s >= t))
                sweep_rows.append(dict(threshold=t, model=tag, fp=c["fp"], fn=c["fn"], sensitivity=c["sensitivity"],
                                       specificity=c["specificity"], precision=c["precision"], f1=c["f1"]))
        out["sweep"] = pd.DataFrame(sweep_rows)
    else:
        A = int(pp["abnormal"].sum())
        N = int(pp["beats"].sum()) - A
        tp = int(pp["caught"].sum())
        fp = int(pp["false_alarms"].sum())
        out["cm_b"] = conf_metrics(N - fp, fp, A - tp, tp, pr_auc=b0["pr_auc"])
        tp_a, tn_a = int(round(a0["sensitivity"] * A)), int(round(a0["specificity"] * N))
        out["cm_a"] = conf_metrics(tn_a, N - tn_a, A - tp_a, tp_a, pr_auc=a0["pr_auc"])
        out["per_patient"] = pp
    return out


def _cm(y, pred):
    pred = np.asarray(pred).astype(int)
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tp = int(((y == 1) & (pred == 1)).sum())
    return tn, fp, fn, tp


# ================================================================== plotly figures
def _base_layout(fig, height, xtitle, ytitle):
    fig.update_layout(plot_bgcolor="#FFFEFC", paper_bgcolor="white", height=height,
                      margin=dict(l=48, r=12, t=26, b=44), showlegend=False,
                      font=dict(family="Inter, system-ui, sans-serif", size=11, color="#334155"))


def _ecg_axes(fig, xmajor, xminor, xtitle, ytitle="rescaled units"):
    common = dict(showgrid=True, gridcolor=GRID_MAJOR, gridwidth=1, zeroline=False, showline=True,
                  linecolor="#CBD5E1", mirror=True, ticks="outside", tickfont=dict(size=10))
    fig.update_xaxes(dtick=xmajor, minor=dict(showgrid=True, gridcolor=GRID_MINOR, gridwidth=0.5, dtick=xminor),
                     title=dict(text=xtitle, font=dict(size=11)), **common)
    fig.update_yaxes(dtick=1.0, minor=dict(showgrid=True, gridcolor=GRID_MINOR, gridwidth=0.5, dtick=0.2),
                     title=dict(text=ytitle, font=dict(size=11)), **common)


def fig_beat(shown, pa, original=None, height=300, uirev="beat"):
    fig = go.Figure()
    if original is not None:
        fig.add_trace(go.Scatter(x=T_MS, y=original, mode="lines", line=dict(color="#94A3B8", width=4),
                                 opacity=0.8, name="reference beat", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=T_MS, y=shown, mode="lines", line=dict(color=NAVY, width=1.8),
                             name="signal presented to model", hovertemplate="%{x:.0f} ms<br>%{y:.2f}<extra></extra>"))
    k = int(np.argmax(np.abs(shown[PRE - 10: PRE + 10]))) + PRE - 10
    fig.add_trace(go.Scatter(x=[T_MS[k]], y=[shown[k]], mode="markers+text", text=["R-peak"], textposition="top right",
                             marker=dict(symbol="diamond", size=9, color=TEAL), textfont=dict(color=TEAL, size=10),
                             hoverinfo="skip"))
    pred = pa >= THR_A
    col = CRIMSON if pred else EMERALD
    fig.add_annotation(xref="paper", yref="paper", x=0.01, y=0.98, xanchor="left", yanchor="top", showarrow=False,
                       text=f"<b>Noise-trained: {'ABNORMAL' if pred else 'NORMAL'}</b>  {pa * 100:.0f}%",
                       font=dict(color=col, size=11, family="JetBrains Mono, ui-monospace, monospace"),
                       bgcolor="white", bordercolor=col, borderwidth=1, borderpad=4)
    lo = float(min(shown.min(), original.min() if original is not None else shown.min())) - 0.6
    hi = float(max(shown.max(), original.max() if original is not None else shown.max())) + 0.9
    _base_layout(fig, height, "", "")
    _ecg_axes(fig, 200, 40, "ms from annotated beat  (grid 40 ms / 200 ms; amplitude rescaled, not mV)")
    fig.update_yaxes(range=[lo, hi])
    fig.update_layout(uirevision=uirev, dragmode="pan")
    return fig


def fig_strip(t, sig, peaks, pa_all, sel, view=8.0, uirev="strip"):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=sig, mode="lines", line=dict(color=NAVY, width=1.1), hoverinfo="skip"))
    flagged = pa_all >= THR_A
    ypk = sig[peaks] + 0.55
    fig.add_trace(go.Scatter(
        x=peaks / FS, y=ypk, mode="markers+text",
        marker=dict(symbol="triangle-down", size=np.where(flagged, 13, 10),
                    color=np.where(flagged, CRIMSON, EMERALD)),
        text=[f"{p * 100:.0f}%" if f else "" for p, f in zip(pa_all, flagged)], textposition="top center",
        textfont=dict(size=10, color=CRIMSON),
        hovertext=[f"Beat {i + 1} · {x:.1f} s<br>P(abnormal) {p * 100:.0f}%" for i, (x, p) in enumerate(zip(peaks / FS, pa_all))],
        hoverinfo="text"))
    fig.add_trace(go.Scatter(x=[peaks[sel] / FS], y=[ypk[sel]], mode="markers", hoverinfo="skip",
                             marker=dict(symbol="circle-open", size=24, color=TEAL, line=dict(width=2.5))))
    c = peaks[sel] / FS
    x0 = float(min(max(c - view / 2, 0), max(t[-1] - view, 0)))
    _base_layout(fig, 340, "", "")
    _ecg_axes(fig, 0.2, 0.04, "seconds  (grid 0.04 s / 0.2 s)")
    fig.update_xaxes(range=[x0, x0 + view], ticklabelstep=5,
                     tickformat=".1f")
    fig.update_yaxes(range=[float(sig.min()) - 0.6, float(sig.max()) + 1.6])
    fig.update_layout(uirevision=uirev, clickmode="event+select")
    return fig


def _line_layout(fig, height=300, xtitle="", ytitle=""):
    fig.update_layout(plot_bgcolor="white", paper_bgcolor="white", height=height, margin=dict(l=48, r=12, t=28, b=44),
                      font=dict(family="Inter, system-ui, sans-serif", size=12, color="#334155"),
                      legend=dict(orientation="h", y=1.12, x=0))
    fig.update_xaxes(title=xtitle, gridcolor="#E2E8F0", zeroline=False, linecolor="#CBD5E1", showline=True)
    fig.update_yaxes(title=ytitle, gridcolor="#E2E8F0", zeroline=False, linecolor="#CBD5E1", showline=True)


# ================================================================== HTML helpers
def q(tip):
    return f'<span class="q" tabindex="0" data-tip="{tip}">?</span>'


def badge(text, kind):
    return f'<span class="badge b-{kind}">{text}</span>'


CUTOFF_TIP = ("Classification threshold: the cutoff on the model's score. A beat is predicted abnormal when its score "
              "reaches the threshold. It was tuned on validation patients and then frozen. It is a model setting, not a clinical standard.")
PROB_TIP = ("Model score for the abnormal class (0-100%). It is not a calibrated clinical probability: "
            "a 93% score does not mean a 93% chance of disease.")


def ptitle(left, meta=""):
    st.markdown(f'<div style="display:flex;justify-content:space-between;align-items:baseline;margin:0 0 6px">'
                f'<span style="font-weight:650;color:#14243A;font-size:.92rem">{left}</span>'
                f'<span class="fine mono">{meta}</span></div>', unsafe_allow_html=True)


def _mrow(name, color, p, thr):
    pred = p >= thr
    return (f'<div class="mhead"><span class="mname"><span class="dot" style="background:{color}"></span>{name}</span>'
            f'{badge("ABNORMAL", "abn") if pred else badge("NORMAL", "norm")}</div>'
            f'<div class="mpct">{p * 100:.0f}%</div>'
            f'<div class="bar"><div class="fill" style="width:{p * 100:.1f}%;background:{color}"></div>'
            f'<div class="tick" style="left:{thr * 100:.1f}%"></div></div>'
            f'<div class="fine" style="margin-bottom:8px">score for the abnormal class{q(PROB_TIP)} · '
            f'threshold {thr * 100:.0f}%{q(CUTOFF_TIP)} · predicted {"abnormal" if pred else "normal"}</div>')


def assessment_html(pb, pa, true_label=None, nidx=None, title=None):
    pred_a, pred_b = pa >= THR_A, pb >= THR_B
    agree = pred_a == pred_b
    h = '<div class="dsum">'
    if title:
        h += f'<div class="row"><span class="l">Selected beat</span><span class="r mono">{title}</span></div>'
    h += _mrow("Noise-trained", C_AUG, pa, THR_A) + _mrow("Clean-trained", C_BASE, pb, THR_B)
    h += ('<div class="row"><span class="l">Model agreement</span><span class="r">'
          + (badge("AGREE", "norm") if agree else badge("DISAGREE", "warn"))
          + f' <span class="fine mono">Δ score {abs(pa - pb) * 100:.0f} pts</span></span></div>')
    if true_label is not None:
        h += ('<div class="row"><span class="l">Reference label (database annotation)</span><span class="r">'
              + (badge("ABNORMAL", "abn") if true_label else badge("NORMAL", "norm")) + '</span></div>')
        for nm, pr in (("Noise-trained", pred_a), ("Clean-trained", pred_b)):
            if int(pr) == true_label:
                res = badge("MATCH", "norm")
            else:
                res = badge("FALSE NEGATIVE", "warn") if true_label else badge("FALSE POSITIVE", "warn")
            h += f'<div class="row"><span class="l">{nm} vs reference</span><span class="r">{res}</span></div>'
    if nidx is not None:
        ntxt, nk = noise_class(nidx)
        h += (f'<div class="row"><span class="l">Beat noise estimate{q("Heuristic: high-frequency residual relative to beat amplitude. Heavy noise makes both models less reliable.")}'
              f'</span><span class="r">{badge(ntxt.upper(), nk)}</span></div>')
    why = []
    if not agree:
        if abs(THR_A - THR_B) > 0.2:
            why.append(f"The models use different thresholds ({THR_A:.0%} and {THR_B:.0%}), so similar scores can give different predictions.")
        if nidx is not None and nidx >= NOISE_CLEAN:
            why.append("This beat contains noise. The clean-trained model never saw noise in training and tends to react to it.")
        elif nidx is not None:
            why.append("The beat looks clean, so the disagreement reflects model uncertainty about its shape.")
    if why:
        h += '<div class="fine" style="margin-top:8px"><b>Why they may differ.</b> ' + " ".join(why) + "</div>"
    h += ('<div class="fine" style="margin-top:8px">Predictions are model outputs. A predicted-normal beat is not '
          'medically normal, and a predicted-abnormal beat is not a diagnosis.</div></div>')
    return h


def dist_bar(n_norm, n_abn, c_norm=EMERALD, c_abn=CRIMSON):
    tot = max(n_norm + n_abn, 1)
    return ('<div class="dist">'
            f'<div style="width:{n_norm / tot * 100:.1f}%;background:{c_norm}"></div>'
            f'<div style="width:{n_abn / tot * 100:.1f}%;background:{c_abn}"></div></div>'
            f'<div class="fine"><span class="dot" style="background:{c_norm}"></span>Classified normal '
            f'<b class="mono">{n_norm}</b> ({n_norm / tot:.0%}) &nbsp;&nbsp; '
            f'<span class="dot" style="background:{c_abn}"></span>Flagged abnormal <b class="mono">{n_abn}</b> ({n_abn / tot:.0%})</div>')


def label_name(v):
    return "ABNORMAL" if v else "normal"


# ================================================================== design helpers
def stats_html(items):
    """Flat stat row. items: (label, value, unit, note)."""
    h = '<div class="stats">'
    for k, v, u, n in items:
        h += (f'<div class="stat"><div class="k">{k}</div><div class="v">{v}<small>{u}</small></div>'
              f'<div class="n">{n}</div></div>')
    return h + "</div>"


def section(title, sub=""):
    st.markdown(f'<div class="h-sec">{title}</div>' + (f'<div class="sub">{sub}</div>' if sub else ""),
                unsafe_allow_html=True)


def readme(text):
    st.markdown(f'<div class="howto"><b>How to read this graph:</b> {text}</div>', unsafe_allow_html=True)


def bridge(text):
    st.markdown(f'<div class="bridge">{text} <span>↓</span></div>', unsafe_allow_html=True)


def take(text):
    st.markdown(f'<div class="take">{text}</div>', unsafe_allow_html=True)


def pct(v, d=0):
    return "n/a" if v is None or not np.isfinite(v) else f"{v * 100:.{d}f}%"


def m3(v):
    if v is None:
        return "not exported"
    return "undefined" if isinstance(v, float) and not np.isfinite(v) else f"{v:.3f}"


# ================================================================== page: brand + navigation
st.markdown(CSS, unsafe_allow_html=True)
st.markdown('<div class="notice"><b>ML PROJECT · NOT FOR CLINICAL USE</b>'
            '<span>Not a medical device. Output is not a diagnosis and must not guide patient care.</span></div>', unsafe_allow_html=True)

P_START, P_AN, P_PERF, P_INFO = "Start here", "Analyze a recording", "Model performance", "Model information"
if "page" not in st.session_state:
    st.session_state.page = P_START


def _jump(p):
    st.session_state.page = p


_cb, _cn = st.columns([1.15, 2], gap="large", vertical_alignment="center")
_cb.markdown('<div class="brandrow"><div class="mark"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#F8F8F5" '
             'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="2,13 7,13 9,5 12,20 15,9 17,13 22,13"/></svg></div>'
             '<div><div class="name">ECG Sensor Classifier</div><div class="tag">Beat-level classification · MIT-BIH Arrhythmia Database</div></div></div>',
             unsafe_allow_html=True)
with _cn:
    with st.container(key="pagenav"):
        page = st.radio("Page", [P_START, P_AN, P_PERF, P_INFO], horizontal=True, key="page", label_visibility="collapsed")
st.markdown('<div class="navrule"></div>', unsafe_allow_html=True)


def footer():
    st.markdown(
        '<div class="footer"><b>For demonstration and education only.</b> Not a medical device; not cleared or approved by any regulatory authority. '
        'Output is not a diagnosis and must not guide patient care.<br>'
        'Data: MIT-BIH Arrhythmia Database, PhysioNet. Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. '
        'IEEE Eng Med Biol 20(3):45-50 (2001). Goldberger AL et al. PhysioBank, PhysioToolkit, and PhysioNet. '
        'Circulation 101(23):e215-e220 (2000).</div>', unsafe_allow_html=True)


# ================================================================== START (editorial landing)
def _term(word, tip):
    return f'<span class="term" tabindex="0" data-tip="{tip}">{word}</span>'


def hero_ecg_html(sig, labels_ref, preds, fs=FS, seconds=8):
    """Self-contained animated ECG: a pen draws real beats; each beat is boxed (segmented) and labelled with a real model output."""
    n = seconds * fs
    y = np.asarray(sig[:n], float)
    W, H, ml, mt, mb = 780, 300, 18, 30, 34
    ymin, ymax = float(y.min()) - 0.4, float(y.max()) + 2.2
    px = lambda i: ml + (W - 2 * ml) * i / n
    py = lambda v: mt + (H - mt - mb) * (1 - (v - ymin) / (ymax - ymin))
    pts = " ".join(f"{px(i):.1f},{py(v):.1f}" for i, v in enumerate(y))
    beats = []
    for k in range(n // LEN):
        p = k * LEN + PRE
        beats.append(dict(x0=px(p - PRE), x1=px(p - PRE + LEN), xc=px(p), yc=py(y[p]) - 12, pa=float(preds[k]),
                          ref=int(labels_ref[k])))
    grid = "".join(f'<line x1="{px(i * fs):.1f}" y1="{mt}" x2="{px(i * fs):.1f}" y2="{H - mb}" stroke="#EFE3D6" stroke-width="1"/>'
                   f'<text x="{px(i * fs):.1f}" y="{H - 14}" font-size="10" fill="#687385" text-anchor="middle">{i}s</text>' for i in range(seconds + 1))
    return f"""
<style>body{{margin:0;font-family:Inter,system-ui,sans-serif;background:#fff}} .w{{border:1px solid #E2E5E9;border-radius:6px;background:#fff;padding:6px 8px 4px}}
.leg{{display:flex;gap:16px;font-size:11px;color:#687385;padding:2px 6px 4px}} .leg i{{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}}</style>
<div class="w"><svg viewBox="0 0 {W} {H}" width="100%" id="s">
<text x="{ml}" y="16" font-size="11" fill="#687385" font-family="JetBrains Mono,monospace">LIVE: SIGNAL -> BEAT WINDOWS -> MODEL OUTPUT</text>
{grid}
<g id="boxes"></g><polyline id="p" points="{pts}" fill="none" stroke="#14243A" stroke-width="1.5" stroke-linejoin="round"/>
<g id="labs"></g></svg>
<div class="leg"><span><i style="background:#EAF0FA;border:1px solid #9DB7E3"></i>200-sample beat window</span>
<span><i style="background:#2E8B64"></i>predicted normal</span><span><i style="background:#C2412D"></i>predicted abnormal</span>
<span style="margin-left:auto">noise-trained model output on real MIT-BIH beats</span></div></div>
<script>
const B={json.dumps(beats)}; const THR={THR_A:.4f}; const NS="http://www.w3.org/2000/svg";
const p=document.getElementById('p'), L=p.getTotalLength(); p.style.strokeDasharray=L;
const boxes=document.getElementById('boxes'), labs=document.getElementById('labs');
const els=B.map(b=>{{const r=document.createElementNS(NS,'rect'); r.setAttribute('x',b.x0); r.setAttribute('y',{mt}); r.setAttribute('width',b.x1-b.x0);
 r.setAttribute('height',{H - mt - mb}); r.setAttribute('fill','#EAF0FA'); r.setAttribute('stroke','#9DB7E3'); r.setAttribute('opacity',0); boxes.appendChild(r);
 const abn=b.pa>=THR; const g=document.createElementNS(NS,'g'); g.setAttribute('opacity',0);
 const t=document.createElementNS(NS,'text'); t.setAttribute('x',b.xc); t.setAttribute('y',b.yc-8); t.setAttribute('text-anchor','middle'); t.setAttribute('font-size','10');
 t.setAttribute('font-family','JetBrains Mono,monospace'); t.setAttribute('fill',abn?'#C2412D':'#2E8B64'); t.textContent=(abn?'abn ':'nor ')+Math.round(b.pa*100)+'%';
 const tri=document.createElementNS(NS,'polygon'); tri.setAttribute('points',(b.xc-5)+','+(b.yc-2)+' '+(b.xc+5)+','+(b.yc-2)+' '+b.xc+','+(b.yc+6)); tri.setAttribute('fill',abn?'#C2412D':'#2E8B64');
 g.appendChild(tri); g.appendChild(t); labs.appendChild(g); return [r,g,b];}});
const DRAW=8000, HOLD=3500; let t0=null;
function frame(ts){{ if(t0===null) t0=ts; let t=(ts-t0)%(DRAW+HOLD); const pr=Math.min(t/DRAW,1);
 p.style.strokeDashoffset=L*(1-pr); const xnow={ml}+({W}-2*{ml})*pr;
 els.forEach(([r,g,b])=>{{ r.setAttribute('opacity', xnow>b.xc+4?1:(xnow>b.x0?0.5:0)); g.setAttribute('opacity', xnow>b.xc+30?1:0); }});
 requestAnimationFrame(frame);}}
requestAnimationFrame(frame);
</script>"""


SEC_COLORS = ["#F8F8F5", "#E8EFFA", "#F8ECDD", "#E6F0EA", "#EDEBF5", "#FBEBE3", "#E4ECF1", "#FFFFFF", "#F3EEE4", "#EAF1E6", "#DCE6F6"]


def chapters_css():
    css = ""
    for i, c in enumerate(SEC_COLORS):
        css += (f".st-key-sec{i} {{ background:{c}; box-shadow:0 0 0 100vmax {c}; clip-path: inset(0 -100vmax); "
                "padding: 72px 0 84px; min-height: 86vh; justify-content: center; }\n")
    return ("<style>.st-key-land { gap: 0 !important; }\n" + css +
            "section.stMain, [data-testid='stMain'] { overflow-x: hidden; }\n"
            ".st-key-sec0 { min-height: 0 !important; padding: 28px 0 64px !important; justify-content: flex-start !important; }\n"
            "@supports (animation-timeline: view()) { @keyframes rise { from { opacity: 0; transform: translateY(56px); } to { opacity: 1; transform: none; } }\n"
            "  .st-key-land [class*='st-key-sec'] > [data-testid='stElementContainer'], .st-key-land [class*='st-key-sec'] > [data-testid='stHorizontalBlock'] "
            "{ animation: rise linear both; animation-timeline: view(); animation-range: entry 0% entry 35%; } }\n</style>")


def sec_tag(n, total, name):
    st.markdown(f'<div class="sec-label"><span style="color:#14243A">{n:02d}</span> / {total:02d} &nbsp;—&nbsp; {name}</div>', unsafe_allow_html=True)


if page == P_START:
    gb = {r["level"]: r for r in nb["Gaussian noise"]}
    ga = {r["level"]: r for r in na["Gaussian noise"]}
    pp0 = pd.DataFrame(R["per_patient_baseline"])
    n_test, n_pat, n_abn = int(pp0["beats"].sum()), len(pp0), int(pp0["abnormal"].sum())
    rnd = R["random_pr_auc"]
    _ds, _dt = demo_recording()
    _dw = np.stack([_ds[k * LEN:(k + 1) * LEN] for k in range(len(_ds) // LEN)]).astype(np.float32)
    _dpa, _dpb = run(sess_aug, _dw), run(sess_base, _dw)
    TOT = 7
    _all_hero = all(a_["pr_auc"] > b_["pr_auc"] for k_ in ("Gaussian noise", "Baseline wander") for a_, b_ in zip(na[k_], nb[k_]))

    def title(t):
        st.markdown(f'<div class="sec-title">{t}</div>', unsafe_allow_html=True)

    def body(t):
        st.markdown(f'<div class="sec-body">{t}</div>', unsafe_allow_html=True)

    st.markdown(chapters_css(), unsafe_allow_html=True)
    with st.container(key="land"):
        # ============================================================ HERO
        with st.container(key="sec0"):
            hA, hB = st.columns([1, 1.15], gap="large", vertical_alignment="center")
            with hA:
                st.markdown(
                    '<div class="sec-label">ML project · ECG beat classification</div>'
                    '<div class="hero-title">Noise-robust <em>ECG beat</em> classifier.</div>'
                    '<div class="hero-tag">Classifies each heartbeat as normal or abnormal, and checks whether training with noise keeps the model reliable on noisy signals.</div>'
                    '<div class="hero-sub">Two 1D convolutional neural networks with identical architecture: one trained on clean beats, one trained with simulated noise added. Tested on patients from the MIT-BIH Arrhythmia Database that were never used for training.</div>',
                    unsafe_allow_html=True)
                b1, b2, _b = st.columns([1.2, 1.2, 1])
                b1.button("Analyze a recording", on_click=_jump, args=(P_AN,), type="primary", use_container_width=True, key="hero_an")
                b2.button("See the results", on_click=_jump, args=(P_PERF,), use_container_width=True, key="hero_pf")
                st.markdown('<div class="fine" style="margin-top:18px">↓ Scroll to learn what an ECG is, what noise does to it, and what the results show.</div>', unsafe_allow_html=True)
            with hB:
                components.html(hero_ecg_html(_ds, _dt, _dpa), height=300)
                st.markdown('<div class="cap">Real MIT-BIH beats, joined end to end for demonstration. The pen draws the signal; each heartbeat is cut into a '
                            '200-sample window and scored by the noise-trained model.</div>'
                            '<div class="steps3"><span><b>1</b>ECG signal (black line)</span><span><b>2</b>cut into 200-sample beats (blue boxes)</span>'
                            '<span><b>3</b>model scores each beat (green = normal, red = abnormal)</span></div>', unsafe_allow_html=True)
            with st.container(key="strip0"):
                st.markdown(
                    '<div class="gstrip"><div><small>The goal</small><p>Classify each heartbeat as normal or abnormal, even when the recording is noisy.</p></div>'
                    '<div><small>The comparison</small><p>The same network trained two ways: on clean beats only, or with simulated noise mixed in.</p></div>'
                    f'<div><small>The finding</small><p>On unseen patients, the noise-trained model scored higher at {"every" if _all_hero else "most"} noise level tested '
                    f'(PR-AUC {ga[0.1]["pr_auc"]:.2f} vs {gb[0.1]["pr_auc"]:.2f} at noise level 0.1).</p></div></div>', unsafe_allow_html=True)

        # ============================================================ 01 WHAT IS AN ECG
        with st.container(key="sec1"):
            sec_tag(1, TOT, "What is an ECG?")
            title("An ECG is a recording of the heart's electrical activity.")
            a1, a2 = st.columns([1, 1.25], gap="large")
            with a1:
                body("Every heartbeat starts as a small electrical wave that spreads across the heart. Electrodes on the skin pick it up, and an "
                     "<b>electrocardiogram (ECG)</b> plots it as a line over time. One heartbeat produces one repeating pattern of bumps and spikes.")
                st.markdown(
                    '<table class="cmpl">'
                    '<tr><td>P wave</td><td>The small bump before the spike: the upper chambers (atria) activating.</td></tr>'
                    '<tr><td>QRS complex</td><td>The sharp spike: the lower chambers (ventricles) contracting. Its peak is the <b>R-peak</b>, which the app uses to find each beat.</td></tr>'
                    '<tr><td>T wave</td><td>The rounded bump after the spike: the ventricles resetting.</td></tr></table>', unsafe_allow_html=True)
                body("<b>What is an abnormal beat?</b> An <b>arrhythmia</b> is any irregularity in the heart's rhythm or in how a beat is produced. "
                     "A cardiologist can often spot it from the beat's shape: an early beat, a wider spike, a missing P wave. This project learns to "
                     "separate <b>normal</b> beats from <b>abnormal</b> ones using beats that cardiologists already labeled.")
            with a2:
                _nb = int(np.where(labels == 0)[0][[P_BASE[i] < THR_B and P_AUG[i] < THR_A for i in np.where(labels == 0)[0]]][0])
                _b0 = beats[_nb]
                _pm = (T_MS > -230) & (T_MS < -60); _tm = (T_MS > 110) & (T_MS < 300)
                _pi = np.where(_pm)[0][int(np.argmax(_b0[_pm]))]; _ti = np.where(_tm)[0][int(np.argmax(_b0[_tm]))]
                _ri = PRE
                fa = go.Figure()
                fa.add_vrect(x0=-45, x1=45, fillcolor="#2463C5", opacity=0.10, line_width=0)
                fa.add_trace(go.Scatter(x=T_MS, y=_b0, mode="lines", line=dict(color=NAVY, width=2.2), hoverinfo="skip"))
                for xi, yi, txt, ay in ((_pi, _b0[_pi], "P wave", -42), (_ri, _b0[_ri], "R-peak", -10), (_ti, _b0[_ti], "T wave", -42)):
                    fa.add_annotation(x=T_MS[xi], y=yi, text=f"<b>{txt}</b>", showarrow=True, arrowhead=0, arrowcolor="#9AA4B2", ax=0, ay=ay,
                                      font=dict(size=13, color="#14243A"), bgcolor="#fff", bordercolor="#D3D8DE", borderpad=3)
                fa.add_annotation(x=0, y=float(_b0.min()), text="QRS complex<br>(about 0.09 s)", showarrow=False, yshift=-26,
                                  font=dict(size=12, color="#2463C5"))
                _line_layout(fa, 380, "time around the heartbeat (milliseconds; 0 = R-peak)", "signal (rescaled units)")
                fa.update_yaxes(range=[float(_b0.min()) - 1.6, float(_b0.max()) + 1.8])
                st.plotly_chart(fa, key="land_anat", config={"displayModeBar": False})
                st.markdown('<div class="cap">One real normal heartbeat from the database, one 200-sample (0.56 s) window. Wave positions are located on this beat by their usual timing, so treat them as approximate.</div>',
                            unsafe_allow_html=True)

            bridge("Next: what happens when the recording is noisy")
        # ============================================================ 02 WHAT IS NOISE
        with st.container(key="sec2"):
            sec_tag(2, TOT, "What is noise?")
            title("Noise is measurement error, not a heart condition. But it can look like one.")
            n1, n2 = st.columns([1, 1.35], gap="large")
            with n1:
                body("An <b>arrhythmia</b> is a real irregularity in the heart. <b>Noise</b> is anything else that ends up in the recording. "
                     "A noisy ECG can make a normal beat look abnormal (a false alarm) or hide a real abnormal beat, so automated classifiers "
                     "have to cope with it.")
                st.markdown(
                    '<table class="cmpl">'
                    '<tr><td>Baseline wander</td><td>Slow drift of the whole signal from breathing or body movement. <b>Simulated here as "slow drift".</b></td></tr>'
                    '<tr><td>Muscle and electrode noise</td><td>Fast jitter from tensed muscles, or from poor skin contact and moving cables. <b>Simulated here as "random static" (Gaussian noise).</b></td></tr>'
                    '<tr><td>Powerline hum</td><td>50/60 Hz interference from mains electricity. Not simulated; the 40 Hz filter mostly removes it.</td></tr></table>',
                    unsafe_allow_html=True)
                st.markdown('<div class="fine" style="margin-top:8px"><b>Try it on the right:</b> add noise to a real heartbeat and see what each of the two trained models says.</div>', unsafe_allow_html=True)
            with n2:
                dd1, dd2 = st.columns([1, 1], gap="medium")
                ex = dd1.radio("Example beat", ["Normal beat", "Abnormal beat"], horizontal=True, key="land_ex")
                kind = dd2.radio("Noise type", NOISE_KINDS, key="land_kind")
                lvl = st.slider("Noise level (0 = none, 1 = as strong as the heartbeat spike)", 0.0, 1.0, 0.1, 0.05, key="land_lvl")
                want = 0 if ex.startswith("Normal") else 1
                cand = np.where(labels == want)[0]
                ok = [i for i in cand if (P_BASE[i] >= THR_B) == bool(want) and (P_AUG[i] >= THR_A) == bool(want)]
                bi = int(ok[0] if ok else cand[0])
                clean_b = beats[bi]
                noisy_b = add_noise(clean_b, kind, lvl, np.random.default_rng(7))[0]
                npb, npa = float(run(sess_base, noisy_b)[0]), float(run(sess_aug, noisy_b)[0])
                fg = go.Figure()
                if lvl > 0:
                    fg.add_trace(go.Scatter(x=T_MS, y=clean_b, mode="lines", line=dict(color="#CBD2DA", width=4), name="original beat", hoverinfo="skip"))
                fg.add_trace(go.Scatter(x=T_MS, y=noisy_b, mode="lines", line=dict(color=NAVY, width=1.6), name="signal given to the models",
                                        hovertemplate="%{x:.0f} ms<br>%{y:.2f}<extra></extra>"))
                _line_layout(fg, 260, "milliseconds from the annotated beat", "amplitude (rescaled)")
                fg.update_layout(legend=dict(orientation="h", y=1.14, x=0))
                st.plotly_chart(fg, key="land_noise_fig", config={"displayModeBar": False})
                m1, m2 = st.columns(2, gap="medium")
                m1.markdown('<div class="dsum">' + _mrow("Clean-trained", C_BASE, npb, THR_B) + "</div>", unsafe_allow_html=True)
                m2.markdown('<div class="dsum">' + _mrow("Noise-trained", C_AUG, npa, THR_A) + "</div>", unsafe_allow_html=True)
                st.markdown(f'<div class="cap">A cardiologist labeled this beat <b>{"abnormal" if want else "normal"}</b>. One beat is only an illustration; '
                            f'across all {n_test:,} test beats at Gaussian noise 0.1, the clean-trained model leaves just {gb[0.1]["specificity"]:.0%} of normal beats unflagged.</div>',
                            unsafe_allow_html=True)

            bridge("Next: how the model turns a recording into predictions")
        # ============================================================ 04 PIPELINE
        with st.container(key="sec4"):
            sec_tag(3, TOT, "How it works")
            title("From a raw recording to a prediction for every heartbeat.")
            with st.container(key="stage"):
                stage = st.radio("Pipeline stage", ["1 · Recording", "2 · Preprocessing", "3 · Segmentation", "4 · Classification", "5 · Output"],
                                 horizontal=True, key="land_stage", label_visibility="collapsed")
            si = int(stage[0])
            sN = 5 * FS
            t_s = np.arange(sN) / FS
            sig_s = _ds[:sN]
            peaks_s = np.array([k * LEN + PRE for k in range(sN // LEN)])
            e1, e2 = st.columns([1, 2.1], gap="large")
            texts = {
                1: ("Recording", "A single-lead ECG: the voltage between two electrodes over time, sampled 360 times per second. Each spike is one heartbeat.",
                    "Input can be the demo, a patient's beats, or your own CSV/TXT file."),
                2: ("Preprocessing", "A band-pass filter keeps frequencies between 0.5 and 40 Hz. That removes slow drift (below 0.5 Hz) and fast interference (above 40 Hz) but keeps the beat shape. The signal is then rescaled.",
                    "Illustration: the demo strip with simulated drift and static added, then filtered with the same zero-phase Butterworth filter the app uses."),
                3: ("Segmentation", "Each heartbeat is found at its R-peak and cut into a window of 200 samples (0.56 s): 90 before the peak, 110 after. Every window is one input to the model.",
                    "For uploads, peaks come from a simple detector. Patient beats use the database's own annotations."),
                4: ("Classification", "The 1D-CNN reads each window. Three convolutional blocks learn shape features, the network averages them, and it outputs one number: the score for the abnormal class.",
                    "Both models share this architecture and differ only in training data."),
                5: ("Output", "A beat whose score reaches the model's threshold is flagged abnormal. The score is a model output, not a calibrated probability, and the prediction is not a diagnosis.",
                    "Here: the noise-trained model's real output on these beats."),
            }
            ttl, txt, note = texts[si]
            with e1:
                st.markdown(f'<div class="model-h" style="font-size:1.35rem">{ttl}</div><div class="sec-body" style="font-size:.95rem">{txt}</div>'
                            f'<div class="cap">{note}</div>', unsafe_allow_html=True)
            with e2:
                if si == 1:
                    f_ = go.Figure(go.Scatter(x=t_s, y=sig_s, mode="lines", line=dict(color=NAVY, width=1.4), hoverinfo="skip"))
                    _line_layout(f_, 300, "time (seconds)", "amplitude (rescaled)")
                    st.plotly_chart(f_, key="land_p1", config={"displayModeBar": False})
                elif si == 2:
                    rr_ = np.random.default_rng(2)
                    raw_ = sig_s + 0.18 * rr_.normal(size=sN) + 1.2 * np.sin(2 * np.pi * 0.3 * t_s)
                    filt_ = sosfiltfilt(butter(4, [0.5, 40.0], btype="band", fs=FS, output="sos"), raw_)
                    f_ = go.Figure()
                    f_.add_trace(go.Scatter(x=t_s, y=raw_, mode="lines", name="simulated raw signal", line=dict(color="#C9B8A6", width=1.2), hoverinfo="skip"))
                    f_.add_trace(go.Scatter(x=t_s, y=filt_, mode="lines", name="after band-pass filter", line=dict(color=NAVY, width=1.5), hoverinfo="skip"))
                    _line_layout(f_, 300, "time (seconds)", "amplitude")
                    st.plotly_chart(f_, key="land_p2", config={"displayModeBar": False})
                elif si == 3:
                    f_ = go.Figure(go.Scatter(x=t_s, y=sig_s, mode="lines", line=dict(color=NAVY, width=1.4), hoverinfo="skip"))
                    for j, pk in enumerate(peaks_s):
                        f_.add_vrect(x0=(pk - PRE) / FS, x1=(pk - PRE + LEN) / FS, fillcolor="#2463C5" if j % 2 == 0 else "#7FA3DD", opacity=0.10, line_width=0)
                    f_.add_trace(go.Scatter(x=peaks_s / FS, y=sig_s[peaks_s] + 0.5, mode="markers", marker=dict(symbol="triangle-down", size=10, color="#D9894B"),
                                            hovertemplate="R-peak at %{x:.2f} s<extra></extra>", name="R-peak"))
                    _line_layout(f_, 300, "time (seconds)", "amplitude (rescaled)")
                    st.plotly_chart(f_, key="land_p3", config={"displayModeBar": False})
                elif si == 4:
                    k_ = int(np.argmax(_dpa[:len(peaks_s)]))
                    f_ = go.Figure(go.Scatter(x=T_MS, y=_dw[k_], mode="lines", line=dict(color=NAVY, width=1.6), hoverinfo="skip"))
                    _line_layout(f_, 190, "ms from R-peak: the 200-sample window", "")
                    f_.update_layout(margin=dict(l=30, r=8, t=6, b=38))
                    st.plotly_chart(f_, key="land_p4", config={"displayModeBar": False})
                    st.markdown(
                        '<div class="cnn"><div class="blk in"><b>Input</b>1 × 200</div><span class="ar">→</span>'
                        '<div class="blk"><b>Conv block 1</b>16 filters<br>BatchNorm · ReLU</div><span class="ar">→</span>'
                        '<div class="blk"><b>Conv block 2</b>32 filters<br>BatchNorm · ReLU</div><span class="ar">→</span>'
                        '<div class="blk"><b>Conv block 3</b>64 filters<br>BatchNorm · ReLU</div><span class="ar">→</span>'
                        '<div class="blk"><b>Global average pool</b>+ dropout 0.3</div><span class="ar">→</span>'
                        f'<div class="blk out"><b>Score</b>abnormal-class<br>{_dpa[k_] * 100:.0f}% for this beat</div></div>'
                        '<div class="cap">9,217 trainable parameters. The score is the noise-trained model\'s real output for the window above.</div>',
                        unsafe_allow_html=True)
                else:
                    pa5 = _dpa[:len(peaks_s)]
                    fl = pa5 >= THR_A
                    f_ = go.Figure(go.Scatter(x=t_s, y=sig_s, mode="lines", line=dict(color=NAVY, width=1.4), hoverinfo="skip"))
                    f_.add_trace(go.Scatter(x=peaks_s / FS, y=sig_s[peaks_s] + 0.7, mode="markers+text",
                                            marker=dict(symbol="triangle-down", size=12, color=np.where(fl, CRIMSON, EMERALD)),
                                            text=[f"{p * 100:.0f}%" for p in pa5], textposition="top center", textfont=dict(size=11),
                                            hovertemplate="Beat %{x:.2f} s<br>abnormal-class score %{text}<extra></extra>"))
                    _line_layout(f_, 300, "time (seconds)", "amplitude (rescaled)")
                    f_.update_layout(showlegend=False)
                    f_.update_yaxes(range=[float(sig_s.min()) - 0.5, float(sig_s.max()) + 2.2])
                    st.plotly_chart(f_, key="land_p5", config={"displayModeBar": False})
                    st.markdown(f'<div class="cap"><span class="dot" style="background:{EMERALD}"></span>predicted normal &nbsp; '
                                f'<span class="dot" style="background:{CRIMSON}"></span>predicted abnormal (score ≥ {THR_A:.0%}).</div>', unsafe_allow_html=True)

            bridge("Next: the two models being compared")
        # ============================================================ 05 TWO MODELS
        with st.container(key="sec5"):
            sec_tag(4, TOT, "The two models")
            title("Same network, same data. One difference: the training signals.")
            g1, g2 = st.columns(2, gap="large")
            sq_clean = '<div class="batch">' + "<span></span>" * 10 + "</div>"
            sq_noise = '<div class="batch">' + "<span></span>" * 5 + '<span class="n"></span>' * 5 + "</div>"
            with g1:
                st.markdown(f'<div class="model-h"><span class="dot" style="background:{C_BASE};width:12px;height:12px"></span>Clean-trained</div>'
                            '<div class="sec-body" style="font-size:.95rem">Learns only from clean ECG beats. This is the standard setup and the baseline for the comparison.</div>'
                            + sq_clean + '<div class="cap">Every beat in a training batch is clean.</div>', unsafe_allow_html=True)
            with g2:
                st.markdown(f'<div class="model-h"><span class="dot" style="background:{C_AUG};width:12px;height:12px"></span>Noise-trained</div>'
                            '<div class="sec-body" style="font-size:.95rem">Sees the same beats, but half of each batch gets random static or baseline drift added (up to level 0.6), so it learns shapes that survive interference. This is called <b>noise augmentation</b>.</div>'
                            + sq_noise + '<div class="cap">Orange <b>~</b> squares are beats with simulated noise added.</div>', unsafe_allow_html=True)

            bridge("Next: how they did on patients the models never saw")
        # ============================================================ 07 RESULTS
        with st.container(key="sec7"):
            sec_tag(5, TOT, "Results")
            _all_better = all(a_["pr_auc"] > b_["pr_auc"] for k_ in ("Gaussian noise", "Baseline wander") for a_, b_ in zip(na[k_], nb[k_]))
            title("With simulated noise, the noise-trained model scored higher at every level tested." if _all_better
                  else "With simulated noise, the noise-trained model generally scored higher than the clean-trained one.")
            st.markdown(
                '<div class="figrow">'
                f'<div class="fig"><div class="n">{gb[0.0]["pr_auc"]:.3f}<span class="arrow">/</span>{ga[0.0]["pr_auc"]:.3f}</div><div class="l">Test PR-AUC with no added noise<br>clean-trained / noise-trained</div></div>'
                f'<div class="fig"><div class="n">{gb[0.1]["pr_auc"]:.3f}<span class="arrow">/</span>{ga[0.1]["pr_auc"]:.3f}</div><div class="l">At Gaussian noise level 0.1<br>clean-trained / noise-trained</div></div>'
                f'<div class="fig"><div class="n">{gb[1.0]["pr_auc"]:.3f}<span class="arrow">/</span>{ga[1.0]["pr_auc"]:.3f}</div><div class="l">At Gaussian noise level 1.0<br>chance level is {rnd:.3f}</div></div></div>',
                unsafe_allow_html=True)
            st.markdown(f'<div class="cap" style="margin-top:-6px">Scored on {n_pat} patients the models never saw ({n_test:,} beats), with noise added to the test signals. Higher PR-AUC is better; random guessing scores {rnd:.3f}.</div>', unsafe_allow_html=True)
            st.markdown('<div class="cap" style="margin-top:-4px"><b>How to read PR-AUC:</b> 1.0 would mean every abnormal beat is ranked above every normal one. The dotted line is what random guessing scores, so a model only counts if it is clearly above that line.</div>', unsafe_allow_html=True)
            nk = st.radio("Noise added to the test signals", ["Gaussian noise", "Baseline wander"], horizontal=True, key="home_nk",
                          help="Gaussian noise: random static. Baseline wander: slow drifting of the signal, like breathing or movement.")
            fig = go.Figure()
            for nm, dd, colr in (("Clean-trained", nb[nk], C_BASE), ("Noise-trained", na[nk], C_AUG)):
                fig.add_trace(go.Scatter(x=[r["level"] for r in dd], y=[r["pr_auc"] for r in dd], name=nm, mode="lines+markers",
                                         line=dict(color=colr, width=3), marker=dict(size=9),
                                         hovertemplate=f"{nm}<br>noise level %{{x}}<br>PR-AUC %{{y:.3f}}<extra></extra>"))
            fig.add_hline(y=rnd, line=dict(color="#9AA4B2", dash="dot", width=1.2), annotation_text=f"chance level, random guessing ({rnd:.3f})",
                          annotation_font_size=11, annotation_position="top right")
            _ib = {r["level"]: r["pr_auc"] for r in nb[nk]}; _ia = {r["level"]: r["pr_auc"] for r in na[nk]}
            if 0.1 in _ib and 0.1 in _ia:
                fig.add_annotation(x=0.1, y=_ia[0.1], text="noise-trained<br>holds up", showarrow=True, arrowhead=0, ax=60, ay=-34,
                                   font=dict(size=11, color=C_AUG), bgcolor="#fff", bordercolor=C_AUG, borderpad=3)
                fig.add_annotation(x=0.1, y=_ib[0.1], text="clean-trained<br>drops sharply", showarrow=True, arrowhead=0, ax=70, ay=40,
                                   font=dict(size=11, color=C_BASE), bgcolor="#fff", bordercolor=C_BASE, borderpad=3)
            _line_layout(fig, 400, "amount of noise added to the test signals (0 = none)", "test PR-AUC (higher is better)")
            fig.update_yaxes(range=[0, 0.8])
            st.plotly_chart(fig, key="home_noise", config={"displayModeBar": False})
            n_better = sum(a_["pr_auc"] > b_["pr_auc"] for a_, b_ in zip(na[nk], nb[nk]))
            _nk_txt = "Gaussian noise" if nk.startswith("Gauss") else "baseline wander"
            take(f"<b>What this shows:</b> the noise-trained model scored higher than the clean-trained one at {n_better} of {len(na[nk])} noise levels ({_nk_txt}). "
                 f"With Gaussian noise at level 0.1, the clean-trained model's PR-AUC drops from {gb[0.0]['pr_auc']:.3f} to {gb[0.1]['pr_auc']:.3f} and reaches chance level by 0.2; "
                 f"the noise-trained model keeps {ga[0.1]['pr_auc']:.3f}. Baseline wander shows the same direction with a smaller gap. Both models decline as noise grows.")
            st.button("Try the two models yourself in the analyzer →", on_click=_jump, args=(P_AN,), type="primary", key="res_to_an")
            q1, q2 = st.columns([1.3, 1], gap="large")
            with q1:
                figp = go.Figure(go.Bar(x=pp0["record"], y=pp0["caught"] / pp0["abnormal"], marker_color=C_BASE,
                                        text=[f"n={a}" for a in pp0["abnormal"]], textposition="outside",
                                        hovertemplate="Patient %{x}<br>sensitivity %{y:.0%}<extra></extra>"))
                _line_layout(figp, 290, "held-out patient (n = abnormal beats)", "sensitivity (share of abnormal beats caught)")
                figp.update_yaxes(range=[0, 1.15], tickformat=".0%")
                st.plotly_chart(figp, key="home_pat", config={"displayModeBar": False})
            with q2:
                sens = pp0["caught"].sum() / pp0["abnormal"].sum()
                few = int((pp0["abnormal"] <= 3).sum())
                st.markdown('<div class="model-h" style="font-size:1.25rem;margin-top:6px">Results vary by patient</div>'
                            f'<div class="sec-body" style="font-size:.93rem">Across the {n_pat} test patients, the clean-trained model catches {sens:.0%} of abnormal beats overall. '
                            f'Per patient it varies a lot, and {few} of {n_pat} patients have 3 or fewer abnormal beats, so those bars rest on very few beats.</div>'
                            '<div class="cap">Sensitivity at the clean-trained model\'s validation-chosen threshold.</div>', unsafe_allow_html=True)

            bridge("Next: what these results do and do not show")
        # ============================================================ 08 LIMITATIONS
        with st.container(key="sec8"):
            sec_tag(6, TOT, "Limitations")
            title("What these results do and do not show.")
            st.markdown(
                '<div class="lim"><div><h4>They show</h4><ul>'
                '<li>With the simulated noise tested, a model trained with noise held up much better than one trained without it, on patients held out of training.</li>'
                '<li>The gap is large for random static and smaller for slow baseline drift.</li>'
                '<li>Both models miss roughly half of abnormal beats on new patients, so overall performance is modest.</li></ul></div>'
                '<div><h4>They do not show</h4><ul>'
                '<li>How the models cope with real wearable-sensor noise. The noise here is simulated.</li>'
                '<li>Clinical usefulness or safety. This is a demonstration project, not a medical device, and its output is not a diagnosis.</li>'
                '<li>A firm ranking of the models: there are six test patients and one training run per model.</li>'
                '<li>Calibrated probabilities. Scores are model outputs, and the classes are only normal vs abnormal, with no named arrhythmias.</li></ul></div></div>',
                unsafe_allow_html=True)

            bridge("Last: try the models yourself")
        # ============================================================ 10 EXPLORE
        with st.container(key="sec10"):
            sec_tag(7, TOT, "Explore")
            title("Open the analyzer and inspect the models yourself.")
            n1, n2, n3 = st.columns(3, gap="large")
            for col, ttl_, desc, tgt, btn in (
                    (n1, "Analyze a recording", "Use the demo, pick a held-out patient, or upload your own ECG file. Zoom the waveform, step through beats, and compare both models with the reference labels.", P_AN, "Open the analyzer"),
                    (n2, "Model performance", "Scores, error analysis, noise tests, patient-by-patient results and threshold trade-offs, each explained.", P_PERF, "See the evaluation"),
                    (n3, "Model information", "Architecture, data, preprocessing, training of the two models, evaluation method, limitations and deployment.", P_INFO, "Read the details")):
                with col:
                    st.markdown(f'<div class="model-h" style="font-size:1.3rem">{ttl_}</div><div class="sec-body" style="font-size:.92rem;min-height:92px">{desc}</div>',
                                unsafe_allow_html=True)
                    st.button(btn, on_click=_jump, args=(tgt,), key=f"go_{tgt}", type="primary" if tgt == P_AN else "secondary")
            with st.expander("Glossary: terms used in this project"):
                terms = [
                                ("ECG", "Electrocardiogram: a recording of the heart's electrical activity over time."),
                                ("R-peak", "The tallest spike of a heartbeat. Used to find where each beat is."),
                                ("Arrhythmia", "Any irregularity in the heart's rhythm or in how beats are produced."),
                                ("Abnormal beat", "Here: any beat annotated as something other than normal, such as a premature atrial or ventricular beat."),
                                ("Noise / artifact", "Anything in the recording that is not the heart signal: drift, muscle jitter, bad contact, mains hum."),
                                ("1D-CNN", "A neural network that scans a signal with small filters to learn which shapes matter."),
                                ("Training / validation / test", "Training teaches the model; validation picks settings; test scores it once on data it has never seen."),
                                ("Held-out patient", "A patient whose recordings were never used for training or tuning."),
                                ("Noise augmentation", "Adding simulated noise to training examples so the model learns to ignore it."),
                                ("Threshold", "The score a beat must reach to be flagged abnormal. A model setting, not a clinical standard."),
                                ("Sensitivity (recall)", "Of the truly abnormal beats, the share the model flags."),
                                ("Specificity", "Of the truly normal beats, the share the model leaves unflagged."),
                                ("False positive / negative", "A normal beat flagged abnormal (false alarm) / an abnormal beat classified normal (miss)."),
                                ("PR-AUC", "A 0-to-1 score for how well abnormal beats are ranked above normal ones. Random guessing scores the abnormal share (0.088 here)."),
                                ("ONNX", "A portable model file format. The app runs both models from small ONNX files on a CPU."),
                            ]
                st.markdown('<div class="gloss">' + "".join(f'<div><dt>{a}</dt><dd>{b}</dd></div>' for a, b in terms) + "</div>", unsafe_allow_html=True)
    footer()
    st.stop()





# defaults used by every page
source, rec, rec_name, rec_truth, f_up, patient = None, None, None, None, None, ""
b_idxs = np.array([], dtype=int)
cur, flags, n_items, sel, key_now = None, None, 0, 0, "none"

if "sel" not in st.session_state:
    st.session_state.sel = 0
    st.session_state.nav = 0
    st.session_state.rec_key = None

if page == P_AN:
    # ================================================================== page: input bar
    if "sel" not in st.session_state:
        st.session_state.sel = 0
        st.session_state.nav = 0
        st.session_state.rec_key = None

    with st.container(border=True):
        st.markdown('<div class="pick-h">Choose what to look at</div>'
                    '<div class="pick-s">Pick one of the three below.</div>',
                    unsafe_allow_html=True)
        with st.container(key="srcsw"):
            source = st.radio("Input source", [SRC_DEMO, SRC_BENCH, SRC_UP], horizontal=True, label_visibility="collapsed",
                              captions=["Ready-made example", "Real beats from the database", "CSV or TXT from you"])
        rec, rec_name, rec_truth, f_up = None, None, None, None
        b_idxs = np.array([], dtype=int)

        if source == SRC_DEMO:
            st.caption("20 real beats from test patients, joined into one recording.")
            sig, truth_seq = demo_recording()
            try:
                rec = analyze_signal(sig, 360.0, known_peaks=[k * LEN + PRE for k in range(len(truth_seq))])
                rec_name = "demo"
                rec_truth = [int(t) for t in truth_seq]
            except Exception as e:
                st.error(f"Could not analyze the demo: {e}")
        elif source == SRC_UP:
            f_up = st.file_uploader("Drop a CSV or TXT file here, or click Browse", type=["csv", "txt"],
                                    help=f"One ECG lead as numbers. Max 5 MB; the first {MAX_SECONDS} s are analyzed. "
                                         "WFDB .dat and image files are not supported.")
            u1, u2 = st.columns([1, 1], vertical_alignment="bottom")
            with u1:
                fs_in = st.number_input("Sampling rate of your file (Hz)", 50, 2000, 360, step=10,
                                        help="Samples per second. The model expects 360 Hz; other rates are converted automatically.")
            with u2:
                st.download_button("No file? Download a sample to try", sample_csv_bytes(),
                                   file_name="demo_ecg.csv", mime="text/csv", use_container_width=True)
            if f_up is not None:
                try:
                    if f_up.size > 5_000_000:
                        raise ValueError("File is larger than 5 MB.")
                    table = parse_numeric_table(f_up.getvalue())
                    if table.shape[1] == 0 or len(table) < 10:
                        raise ValueError("Could not find a column of numbers in this file.")
                    col_names = [f"column {k + 1}" for k in range(table.shape[1])]
                    col = st.selectbox("Signal column", col_names, index=1 if table.shape[1] >= 2 else 0,
                                       help="If your file has a time column, pick the signal column instead.")
                    rec = analyze_signal(table.iloc[:, col_names.index(col)].dropna().to_numpy(), float(fs_in))
                    rec_name = f"{f_up.name}-{f_up.size}-{col}-{fs_in}"
                except Exception as e:
                    st.error(f"Could not analyze this file: {e}")
            else:
                pass
        else:
            patient = st.selectbox("Patient record (6 test patients the models never saw)", ["All test patients"] + sorted(set(patients)))
            with st.expander("Optional filters"):
                f1, f2 = st.columns(2)
                true_filter = f1.selectbox("Doctor's label", ["Any", "Normal", "Abnormal"],
                                           help="What a cardiologist annotated each beat as in the database.")
                outcome_filter = f2.selectbox("Model result", [
                    "Any outcome", "Both models correct", "Clean-trained model wrong",
                    "Noise-trained model wrong", "Both models wrong"],
                    help="Show only beats where the models agreed or disagreed with the doctor's label.")
            mask = np.ones(len(beats), bool)
            if patient != "All test patients":
                mask &= patients == patient
            if true_filter == "Normal":
                mask &= labels == 0
            elif true_filter == "Abnormal":
                mask &= labels == 1
            if outcome_filter == "Both models correct":
                mask &= ~WRONG_BASE & ~WRONG_AUG
            elif outcome_filter == "Clean-trained model wrong":
                mask &= WRONG_BASE
            elif outcome_filter == "Noise-trained model wrong":
                mask &= WRONG_AUG
            elif outcome_filter == "Both models wrong":
                mask &= WRONG_BASE & WRONG_AUG
            b_idxs = np.where(mask)[0]
            st.caption(f"{len(b_idxs)} beats to browse. This sample is balanced between normal and abnormal, so it is not the real test score.")
            if len(b_idxs) == 0:
                st.warning("No beats match these filters.")

    # reset the selection when the recording changes
    key_now = f"{source}|{rec_name}|{len(b_idxs)}|{patient if source == SRC_BENCH else ''}"
    if st.session_state.rec_key != key_now:
        st.session_state.rec_key = key_now
        st.session_state.sel = 0
        st.session_state.nav += 1

    # ---- shared selection state
    n_items = len(rec["peaks"]) if rec is not None else len(b_idxs)
    st.session_state.sel = int(min(max(st.session_state.sel, 0), max(n_items - 1, 0)))
    sel = st.session_state.sel


    def go_to(delta=None, flagged_next=False, flags=None):
        s = st.session_state
        if flagged_next and flags is not None:
            after = np.where(flags[s.sel + 1:])[0]
            s.sel = int(s.sel + 1 + after[0]) if len(after) else (int(np.where(flags)[0][0]) if flags.any() else s.sel)
        elif delta is not None:
            s.sel = int(s.sel + delta)
        s.nav += 1


    # ---- derived data for the selected item
    cur = None
    if rec is not None and n_items:
        pb_all, pa_all = run(sess_base, rec["windows"]), run(sess_aug, rec["windows"])
        flags = pa_all >= THR_A
        cur = dict(beat=rec["windows"][sel], pb=float(pb_all[sel]), pa=float(pa_all[sel]),
                   true=(rec_truth[sel] if rec_truth else None),
                   title=f"Beat {sel + 1}/{n_items} at {rec['peaks'][sel] / FS:.1f} s")
    elif source == SRC_BENCH and n_items:
        i = int(b_idxs[sel])
        cur = dict(beat=beats[i], pb=float(P_BASE[i]), pa=float(P_AUG[i]), true=int(labels[i]),
                   title=f"Record {patients[i]} · beat {sel + 1}/{n_items}")
        flags = None
    else:
        flags = None
    if cur is not None:
        cur["nidx"] = noise_index(cur["beat"])

    # ================================================================== page: main tabs
    if "_goto_view" in st.session_state:
        st.session_state.view = st.session_state.pop("_goto_view")
    with st.container(key="viewsw"):
        view = st.radio("View", ["Recording overview", "ECG explorer"], horizontal=True, key="view",
                        label_visibility="collapsed")
    st.markdown('<div class="vdesc"><div class="' + ("on" if view == "Recording overview" else "") + '"><b>Recording overview:</b> the whole recording at a glance: '
                'how many beats, how many flagged, signal quality and which beats scored highest.</div>'
                '<div class="' + ("on" if view == "ECG explorer" else "") + '"><b>ECG explorer:</b> one beat at a time: its waveform, both models\' '
                'predictions and the doctor\'s label side by side.</div></div>', unsafe_allow_html=True)

    # ------------------------------------------------------------------ overview
    if view == "Recording overview":
        if rec is not None and n_items:
            with st.container(border=True):
                nflag = int(flags.sum())
                is_demo = source == SRC_DEMO
                na_hr = "—"
                demo_note = "Not meaningful for the demo"
                st.markdown(stats_html([
                    ("Beats analyzed", f"{n_items}", "", "heartbeats found"),
                    ("Flagged abnormal", f"{nflag}", f"of {n_items} · {nflag / n_items:.0%}",
                     "score above threshold; not a diagnosis"),
                    ("Signal quality", rec["quality"], "",
                     ("; ".join(rec["reasons"]) if rec["reasons"] else "no problems found")),
                    ("Mean heart rate", na_hr if is_demo or not np.isfinite(rec["hr"]) else f"{rec['hr']:.0f}", "" if is_demo else "bpm",
                     demo_note if is_demo else "from beat timing"),
                    ("HRV (SDNN)", na_hr if is_demo or not np.isfinite(rec["sdnn"]) else f"{rec['sdnn']:.0f}", "" if is_demo else "ms",
                     demo_note if is_demo else "beat-to-beat variation"),
                    ("Duration", f"{rec['seconds']:.1f}", "s", "analyzed"),
                ]), unsafe_allow_html=True)
                if is_demo:
                    take(f"<b>Demo recording:</b> {n_items} real beats joined end to end, and all {n_items} are analyzed. For the demo the beat "
                         "positions are known exactly, so no beat detector is used (uploaded files do use one, and it can miss faint beats). "
                         "Heart rate and variability are not meaningful because the beats are joined at fixed spacing.")
                if rec["quality"] != "Good":
                    st.warning(f"Signal quality {rec['quality'].lower()}: " + "; ".join(rec["reasons"]) + ". Treat results with extra caution.")
                if rec["sign"] < 0:
                    st.caption("The trace appeared inverted and was flipped for beat detection.")

            _cL, _cR = st.columns([1, 1.8], gap="medium")
            with _cL:
                with st.container(border=True):
                    section("How many beats were flagged?", "Noise-trained model at its frozen threshold")
                    st.markdown(dist_bar(n_items - nflag, nflag), unsafe_allow_html=True)
                    if rec_truth and all(t is not None for t in rec_truth):
                        n_true = int(sum(rec_truth))
                        st.markdown(f'<div class="fine">Reference annotation for this recording: {n_true} abnormal, '
                                    f'{n_items - n_true} normal.</div>', unsafe_allow_html=True)

            with _cR:
                with st.container(border=True):
                    section("How does abnormal-class probability vary across the recording?",
                            "Model score per beat · dashed lines are each model's classification threshold")
                    tt = rec["peaks"] / FS
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=tt, y=pa_all * 100, mode="lines+markers", name="Noise-trained",
                                             line=dict(color=C_AUG, width=1.8),
                                             marker=dict(size=np.where(np.arange(n_items) == sel, 11, 6),
                                                         color=np.where(flags, CRIMSON, C_AUG)),
                                             customdata=np.arange(1, n_items + 1),
                                             hovertemplate="Beat %{customdata} · %{x:.1f} s<br>Noise-trained %{y:.0f}%<extra></extra>"))
                    fig.add_trace(go.Scatter(x=tt, y=pb_all * 100, mode="lines", name="Clean-trained",
                                             line=dict(color=C_BASE, width=1.4), customdata=np.arange(1, n_items + 1),
                                             hovertemplate="Beat %{customdata} · %{x:.1f} s<br>Clean-trained %{y:.0f}%<extra></extra>"))
                    fig.add_hline(y=THR_A * 100, line=dict(color=C_AUG, dash="dash", width=1))
                    fig.add_hline(y=THR_B * 100, line=dict(color=C_BASE, dash="dash", width=1))
                    fig.add_vline(x=float(tt[sel]), line=dict(color=NAVY, width=1, dash="dot"))
                    _line_layout(fig, 330, "time in recording (s)", "abnormal-class score (%)")
                    fig.update_yaxes(range=[-3, 103])
                    st.plotly_chart(fig, key="trend_prob", config={"displayModeBar": False})
                    readme("each point is one beat (x: when it occurs, y: the model's abnormal-class score, 0-100%). Higher = the model finds the beat more abnormal. "
                           "A beat is flagged when its line is above that model's dashed threshold. Blue = noise-trained, orange = clean-trained.")
                    n_dis = int(((pa_all >= THR_A) != (pb_all >= THR_B)).sum())
                    st.markdown(f'<div class="fine">Highlighted beat: {sel + 1} (dotted line). The models disagree on {n_dis} of {n_items} beats. '
                                'Scores are model outputs, not calibrated probabilities.</div>', unsafe_allow_html=True)

            with st.container(border=True):
                section("Which beats scored highest?", "Select a row to open that beat in the ECG explorer")
                order = np.argsort(-pa_all)[:min(10, n_items)]
                rows = []
                for i in order:
                    tr_ = rec_truth[i] if rec_truth else None
                    pr_ = pa_all[i] >= THR_A
                    res = "—" if tr_ is None else ("match" if int(pr_) == tr_ else ("false negative" if tr_ else "false positive"))
                    rows.append({"Beat": int(i + 1), "Time (s)": round(float(tt[i]), 1), "Noise-trained score": float(pa_all[i] * 100),
                                 "Prediction": "abnormal" if pr_ else "normal", "Clean-trained score": float(pb_all[i] * 100),
                                 "Reference": "—" if tr_ is None else ("abnormal" if tr_ else "normal"), "Result": res})
                tdf = pd.DataFrame(rows)
                evt = st.dataframe(
                    tdf, hide_index=True, on_select="rerun", selection_mode="single-row", key=f"tbl-{st.session_state.nav}",
                    column_config={
                        "Beat": st.column_config.NumberColumn(format="%d", width="small"),
                        "Time (s)": st.column_config.NumberColumn(format="%.1f", width="small"),
                        "Noise-trained score": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100),
                        "Clean-trained score": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100)})
                if evt is not None and evt.selection.rows:
                    st.session_state.sel = int(tdf.iloc[evt.selection.rows[0]]["Beat"]) - 1
                    st.session_state.nav += 1
                    st.session_state["_goto_view"] = "ECG explorer"
                    st.rerun()
                st.markdown('<div class="fine">Reference: database annotation, available for the demo and patient beats. '
                            'Result compares the noise-trained prediction with the reference.</div>', unsafe_allow_html=True)
        elif source == SRC_BENCH:
            section("Held-out cohort", "Six patients the model never saw during training or tuning")
            if SC is not None:
                yv, pv = SC["y"], SC["pa"] >= THR_A
                src_note = "all 13,787 test beats"
            else:
                yv, pv = labels, P_AUG >= THR_A
                src_note = "the class-balanced benchmark sample, not the full test set"
            n_all, n_flag_all, n_abn = len(yv), int(pv.sum()), int(yv.sum())
            st.markdown(stats_html([
                ("Patients", "6", "", "MIT-BIH records"), ("Beats", f"{n_all:,}", "", src_note),
                ("Annotated abnormal", f"{n_abn:,}", f"{n_abn / n_all:.0%}", "Database reference labels"),
                ("Flagged by model", f"{n_flag_all:,}", f"{n_flag_all / n_all:.0%}", "Noise-trained model")]), unsafe_allow_html=True)
            st.markdown(dist_bar(n_all - n_flag_all, n_flag_all), unsafe_allow_html=True)
            pat_arr = SC["pat"] if SC is not None else patients
            rows = []
            for p in sorted(set(pat_arr)):
                mm = pat_arr == p
                rows.append({"Patient": p, "Beats": int(mm.sum()), "Annotated abnormal": int(yv[mm].sum()), "Flagged": int(pv[mm].sum())})
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            st.caption("Open the ECG explorer to browse individual beats; use the input bar to filter.")
        else:
            st.info("Load a recording in the input bar to see its overview.")

    # ------------------------------------------------------------------ explorer
    else:
        if cur is None:
            st.info("Nothing to show yet. Choose or upload a recording in the input bar.")
        else:
            section("Which beat is selected, and what did each model predict?", cur["title"])
            readme("the top chart is the whole recording (x: time in seconds, y: signal strength in rescaled units). The highlighted window is the selected beat. "
                   "Triangles mark each detected beat: green = noise-trained model says normal, red = abnormal. "
                   "Below it, the selected beat is shown with each model's score (0-100%) next to the doctor's label.")
            left, right = st.columns([2.1, 1], gap="large")
            with left:
                nv = st.columns([1, 1, 1.4, 1.2])
                nv[0].button("◀ Previous", on_click=go_to, kwargs=dict(delta=-1), disabled=sel <= 0, key="b_prev")
                nv[1].button("Next ▶", on_click=go_to, kwargs=dict(delta=1), disabled=sel >= n_items - 1, key="b_next")
                if flags is not None:
                    nv[2].button("Next flagged ▶▶", on_click=go_to, kwargs=dict(flagged_next=True, flags=flags),
                                 disabled=not flags.any(), key="b_nextflag")

                def _goto():
                    st.session_state.sel = int(st.session_state[f"goto-{st.session_state.nav}"]) - 1
                    st.session_state.nav += 1
                nv[3].number_input("Go to beat", 1, max(n_items, 1), sel + 1, 1, key=f"goto-{st.session_state.nav}",
                                   on_change=_goto, label_visibility="collapsed", help="Jump to a beat number.")
                if rec is not None:
                    fig = fig_strip(np.arange(len(rec["signal"])) / FS, rec["signal"], rec["peaks"], pa_all, sel,
                                    uirev=f"{key_now}-{sel}")
                    ev = st.plotly_chart(fig, key=f"strip-{key_now}-{st.session_state.nav}", on_select="rerun",
                                         selection_mode="points",
                                         config={"displaylogo": False, "scrollZoom": True,
                                                 "modeBarButtonsToRemove": ["lasso2d", "select2d"]})
                    pts = ev.selection.points if ev and getattr(ev, "selection", None) else []
                    for pt in pts:
                        if pt.get("curve_number") == 1 and pt.get("point_index") is not None:
                            st.session_state.sel = int(pt["point_index"])
                            st.session_state.nav += 1
                            st.rerun()
                    st.markdown('<div class="fine">Drag to pan, scroll to zoom, double-click to reset. Triangles mark detected R-peaks '
                                '(red = flagged by the noise-trained model, with its score; green = not flagged); the ring is the selected beat. '
                                f'Signal quality: <b>{rec["quality"]}</b>. Use Previous / Next to move between beats.</div>',
                                unsafe_allow_html=True)
                    st.markdown('<div class="h-sec" style="font-size:.9rem;margin-top:14px">Selected beat, 200 samples at 360 Hz</div>',
                                unsafe_allow_html=True)
                st.plotly_chart(fig_beat(cur["beat"], cur["pa"], height=260, uirev=f"{key_now}-{sel}-beat"),
                                key=f"beat-{key_now}-{sel}", config={"displaylogo": False, "scrollZoom": True})
                st.markdown('<div class="fine">90 samples before and 110 after the annotated beat; the R-peak is the main spike of '
                            'the QRS complex. Amplitude is rescaled, not millivolts. P and T waves are not detected.</div>',
                            unsafe_allow_html=True)
            with right:
                with st.container(border=True):
                    st.markdown(assessment_html(cur["pb"], cur["pa"], cur["true"], cur["nidx"], cur["title"]),
                                unsafe_allow_html=True)

# ------------------------------------------------------------------ 3. performance
if page == P_PERF:
    perf = performance()
    cb, ca = perf["cm_b"], perf["cm_a"]
    pp = perf["per_patient"]
    n_te = cb["tn"] + cb["fp"] + cb["fn"] + cb["tp"]
    n_pos = cb["fn"] + cb["tp"]
    ctx = (f"Held-out test set · 6 patients · {n_te:,} beats ({n_pos:,} abnormal, {n_pos / n_te:.1%}) · "
           f"thresholds: clean-trained {THR_B:.0%}, noise-trained {THR_A:.0%} (chosen on validation patients, then frozen)")
    st.markdown('<div class="h-page" style="font-size:1.5rem;margin-top:16px">Model evaluation</div>'
                '<div class="lede" style="font-size:.9rem">Two models with the same architecture: one trained on clean beats, one trained with '
                'simulated noise added. Positive class = abnormal beat.</div>', unsafe_allow_html=True)
    st.markdown('<div class="mgloss">'
                '<div><b>Sensitivity (recall)</b>: of the truly abnormal beats, the share the model catches. Higher = fewer misses.</div>'
                '<div><b>Specificity</b>: of the truly normal beats, the share the model leaves alone. Higher = fewer false alarms.</div>'
                '<div><b>Precision</b>: of the beats the model flags, the share that really are abnormal.</div>'
                '<div><b>PR-AUC</b>: one 0-to-1 score for how well abnormal beats are ranked above normal ones (random guessing scores about 0.09 here).</div>'
                '<div><b>Confusion matrix</b>: a 2-by-2 count of right and wrong calls: true/false positives and negatives.</div>'
                '<div><b>Threshold</b>: the score a beat must reach to be called abnormal. Raise it and the model flags less.</div></div>', unsafe_allow_html=True)
    t_cls, t_noise, t_pat, t_thr = st.tabs(["Classification and errors", "Noise robustness", "Patient-wise results", "Threshold analysis"])

    # ---------------------------------------------------------------- classification
    with t_cls:
        _pL, _pR = st.columns([1.2, 1], gap="medium")
        with _pL:
            with st.container(border=True):
                section("How well does the model identify abnormal beats on unseen patients?", ctx)
                rows = [("Accuracy", "accuracy", "Share of all beats classified correctly. Inflated here because most beats are normal."),
                        ("Precision", "precision", "Of beats flagged abnormal, the share that were abnormal."),
                        ("Recall (sensitivity)", "sensitivity", "Of abnormal beats, the share that were flagged."),
                        ("Specificity", "specificity", "Of normal beats, the share left unflagged."),
                        ("F1 score", "f1", "Harmonic mean of precision and recall."),
                        ("PR-AUC", "pr_auc", f"Precision-recall tradeoff across all thresholds. Chance level is {R['random_pr_auc']:.3f}."),
                        ("ROC-AUC", "auroc", "Ability to rank abnormal above normal beats across all thresholds.")]
                tbl = ('<table class="dx"><tr><th>Metric</th><th class="n"><span class="dot" style="background:#D9894B"></span>Clean-trained</th>'
                       '<th class="n"><span class="dot" style="background:#2463C5"></span>Noise-trained</th><th>What it measures</th></tr>' +
                       "".join(f'<tr><td class="k">{n}</td><td class="n">{m3(cb[k])}</td><td class="n">{m3(ca[k])}</td>'
                               f'<td class="w">{w}</td></tr>' for n, k, w in rows) + "</table>")
                st.markdown(tbl, unsafe_allow_html=True)
                if not perf["has_scores"]:
                    st.markdown('<div class="fine" style="margin-top:6px">ROC-AUC is unavailable: it needs per-beat test scores '
                                '(<span class="mono">test_scores.npz</span>), which have not been exported from the training notebook.</div>',
                                unsafe_allow_html=True)
                take(f"The noise-trained model flags {pct(ca['sensitivity'])} of abnormal beats at {pct(ca['specificity'])} specificity; "
                     f"the clean-trained model flags {pct(cb['sensitivity'])} at {pct(cb['specificity'])}. PR-AUC is "
                     f"{ca['pr_auc']:.3f} versus {cb['pr_auc']:.3f} (chance {R['random_pr_auc']:.3f}). Roughly half of abnormal beats are "
                     "missed by both models on unseen patients.")
                with st.expander("Why PR-AUC?"):
                    st.markdown(f"Only {n_pos / n_te:.1%} of test beats are abnormal, so a model that never flags anything is "
                                f"{1 - n_pos / n_te:.0%} accurate. PR-AUC ignores the true negatives that dominate accuracy and "
                                "measures how well abnormal beats are ranked above normal ones, so it is the main metric here. "
                                "Validation PR-AUC was 0.794 for the clean-trained model: the drop on the test patients is the "
                                "generalization gap that a patient-wise split is designed to expose.")

        with _pR:
            with st.container(border=True):
                section("What kinds of errors does each model make?", "Counts and share of each actual class · abnormal is the positive class")
                c1 = c2 = st
                for col, name, color, c in ((c1, "Clean-trained", C_BASE, cb), (c2, "Noise-trained", C_AUG, ca)):
                    nneg, npos = c["tn"] + c["fp"], c["fn"] + c["tp"]
                    col.markdown(
                        f'<div class="mname" style="font-weight:650;color:#14243A;font-size:.84rem"><span class="dot" style="background:{color}"></span>{name}</div>'
                        "<table class='cm'><tr><th></th><th>Predicted normal</th><th>Predicted abnormal</th></tr>"
                        f"<tr><th>Actual normal</th><td class='num'>{c['tn']:,}<small>TN · {c['tn'] / nneg:.1%}</small></td>"
                        f"<td class='num' style='color:{AMBER}'>{c['fp']:,}<small>FP · {c['fp'] / nneg:.1%}</small></td></tr>"
                        f"<tr><th>Actual abnormal</th><td class='num' style='color:{CRIMSON}'>{c['fn']:,}<small>FN · {c['fn'] / npos:.1%}</small></td>"
                        f"<td class='num'>{c['tp']:,}<small>TP · {c['tp'] / npos:.1%}</small></td></tr></table>", unsafe_allow_html=True)
                if not perf["has_scores"]:
                    st.markdown('<div class="fine">Clean-trained counts come from the saved per-patient results. Noise-trained counts are '
                                'reconstructed from its saved sensitivity and specificity, so they can be off by a beat or two.</div>',
                                unsafe_allow_html=True)
                readme("rows are what the beat really is (doctor's label), columns are what the model said. Top-left and bottom-right are correct. "
                       "Amber = false alarm (normal flagged abnormal). Red = missed abnormal beat. Percentages are within each row.")
                take(f"False positives are normal beats flagged as abnormal ({cb['fp']:,} for clean-trained, {ca['fp']:,} for noise-trained): "
                     f"they create review work. False negatives are abnormal beats classified normal ({cb['fn']:,} and {ca['fn']:,}): "
                     "they are the missed findings. Compared with the clean-trained model, the noise-trained model raised "
                     f"{abs(cb['fp'] - ca['fp']):,} {'fewer' if ca['fp'] < cb['fp'] else 'more'} false alarms and missed "
                     f"{abs(cb['fn'] - ca['fn']):,} {'fewer' if ca['fn'] < cb['fn'] else 'more'} abnormal beats.")

    # ---------------------------------------------------------------- noise
    with t_noise:
        with st.container(border=True):
            lv = [r["level"] for r in nb["Gaussian noise"]]
            section("How does noise during training affect performance on noisy ECG signals?",
                    f"Same held-out test beats with simulated noise added · levels evaluated: {', '.join(f'{x:g}' for x in lv)} · "
                    "level 0 = unchanged signal")
            metric_name = st.radio("Metric", ["PR-AUC", "Sensitivity", "Specificity"], horizontal=True)
            mkey = {"PR-AUC": "pr_auc", "Sensitivity": "sensitivity", "Specificity": "specificity"}[metric_name]
            cols = st.columns(2, gap="large")
            tk = []
            for col, nk in zip(cols, ["Gaussian noise", "Baseline wander"]):
                xb, yb = [r["level"] for r in nb[nk]], [r[mkey] for r in nb[nk]]
                xa, ya = [r["level"] for r in na[nk]], [r[mkey] for r in na[nk]]
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=xb, y=yb, name="Clean-trained", mode="lines+markers", line=dict(color=C_BASE, width=2),
                                         hovertemplate=f"Clean-trained<br>{nk.lower()} %{{x}}<br>{metric_name} %{{y:.3f}}<extra></extra>"))
                fig.add_trace(go.Scatter(x=xa, y=ya, name="Noise-trained", mode="lines+markers", line=dict(color=C_AUG, width=2),
                                         hovertemplate=f"Noise-trained<br>{nk.lower()} %{{x}}<br>{metric_name} %{{y:.3f}}<extra></extra>"))
                if mkey == "pr_auc":
                    fig.add_hline(y=R["random_pr_auc"], line=dict(color="#9CA3AF", dash="dot"), annotation_text="chance",
                                  annotation_font_size=10, annotation_position="bottom right")
                _line_layout(fig, 340, "noise level", metric_name)
                fig.update_yaxes(range=[0, 1.02])
                col.markdown(f'<div class="mname" style="font-weight:650;color:#14243A;font-size:.84rem">{nk}</div>', unsafe_allow_html=True)
                col.plotly_chart(fig, key=f"noise_{nk}_{mkey}", config={"displayModeBar": False})
                d = np.array(ya) - np.array(yb)
                tk.append((nk, d, xa))
            _hi = {"pr_auc": "higher = better at ranking abnormal beats above normal ones; the dotted line is random guessing",
                   "sensitivity": "higher = more abnormal beats caught", "specificity": "higher = fewer normal beats falsely flagged"}[mkey]
            readme(f"x-axis: how much simulated noise was added to the test beats (0 = original signal). y-axis: {metric_name} ({_hi}). "
                   "Orange = clean-trained model, blue = noise-trained model. Conditions: the same 6 held-out patients, models and thresholds fixed in advance, "
                   "noise added only to the test beats.")
            if mkey == "pr_auc":
                parts, ends = [], []
                for nk, d, xs in tk:
                    i = int(np.argmax(d))
                    parts.append(f"{nk}: noise-trained is higher at {int((d > 0).sum())} of {len(d)} levels, "
                                 f"largest gap {d[i]:+.3f} at level {xs[i]:g}")
                    ends.append(f"{d[-1]:+.3f} for {nk.lower()}")
                decl = all(bool(np.all(np.diff(yv) <= 1e-9)) for yv in
                           ([r["pr_auc"] for r in nb[k]] for k in ("Gaussian noise", "Baseline wander")))
                take("PR-AUC. " + "; ".join(parts) + ". At the highest level tested (" + f"{tk[0][2][-1]:g}" + ") the gap is "
                     + " and ".join(ends) + ". The clean-trained model's PR-AUC "
                     + ("falls steadily with noise" if decl else "generally falls with noise")
                     + ". These are single training runs on six test patients, so no significance claim is made.")
            else:
                take("Sensitivity and specificity depend on each model's fixed threshold. Under Gaussian noise the clean-trained model's "
                     "sensitivity rises to nearly 100% while its specificity collapses toward 0%: it flags almost every beat, which is a "
                     "failure, not an improvement. PR-AUC, which ignores the threshold, is the fairer comparison.")
            with st.expander("Exact values"):
                tbl_rows = []
                for nk in ["Gaussian noise", "Baseline wander"]:
                    for rb, ra in zip(nb[nk], na[nk]):
                        tbl_rows.append({"Noise type": nk, "Level": rb["level"],
                                         "Clean-trained": round(rb[mkey], 3), "Noise-trained": round(ra[mkey], 3),
                                         "Difference": round(ra[mkey] - rb[mkey], 3)})
                st.dataframe(pd.DataFrame(tbl_rows), hide_index=True)


    # ---------------------------------------------------------------- patients
    with t_pat:
        with st.container(border=True):
            section("Does performance hold up on patients the model never saw?",
                    "Metrics computed on individual beats, then grouped by patient · each patient was held out of training and tuning")
            both = perf["has_scores"]
            if both:
                d = pp.copy()
                d["normal"] = d["beats"] - d["abnormal"]
                show = pd.DataFrame({"Patient": d["patient"], "Beats": d["beats"], "Abnormal": d["abnormal"],
                                     "Sensitivity (clean)": d["sens_clean"].round(3), "Sensitivity (noise)": d["sens_noise"].round(3),
                                     "Specificity (clean)": d["spec_clean"].round(3), "Specificity (noise)": d["spec_noise"].round(3),
                                     "Missed (clean)": d["missed_clean"], "Missed (noise)": d["missed_noise"],
                                     "False alarms (clean)": d["false_alarms_clean"], "False alarms (noise)": d["false_alarms_noise"]})
                sens_c, sens_n = d["sens_clean"], d["sens_noise"]
            else:
                d = pp.copy()
                d["normal"] = d["beats"] - d["abnormal"]
                sens_c = d["caught"] / d["abnormal"]
                show = pd.DataFrame({"Patient": d["record"], "Beats": d["beats"], "Abnormal": d["abnormal"],
                                     "Caught": d["caught"], "Missed": d["missed"], "Sensitivity": sens_c.round(3),
                                     "False alarms": d["false_alarms"],
                                     "False-alarm rate": (d["false_alarms"] / d["normal"]).round(3)})
            pids = show["Patient"].astype(str)
            fig = go.Figure()
            fig.add_trace(go.Bar(x=pids, y=sens_c, name="Clean-trained", marker_color=C_BASE,
                                 customdata=d["abnormal"], hovertemplate="Patient %{x}<br>sensitivity %{y:.0%} of %{customdata} abnormal beats<extra>Clean-trained</extra>"))
            if both:
                fig.add_trace(go.Bar(x=pids, y=sens_n, name="Noise-trained", marker_color=C_AUG,
                                     customdata=d["abnormal"], hovertemplate="Patient %{x}<br>sensitivity %{y:.0%} of %{customdata} abnormal beats<extra>Noise-trained</extra>"))
            _line_layout(fig, 300, "held-out patient", "sensitivity")
            fig.update_layout(barmode="group")
            fig.update_yaxes(range=[0, 1.05], tickformat=".0%")
            st.plotly_chart(fig, key="pp_bar", config={"displayModeBar": False})
            readme("each group of bars is one held-out patient (x-axis). Bar height = sensitivity (y-axis): the share of that patient's abnormal beats the model caught. "
                   "Taller = fewer misses. Orange = clean-trained, blue = noise-trained. Patients with very few abnormal beats give unreliable bars.")
            st.dataframe(show, hide_index=True)
            few = d["abnormal"] <= 3
            fa_col = d["false_alarms"] if not both else d["false_alarms_clean"]
            top_i = int(np.argmax(fa_col.values))
            take(f"Clean-trained sensitivity ranges from {sens_c.min():.0%} to {sens_c.max():.0%} across patients. "
                 f"{int(few.sum())} of {len(d)} patients have 3 or fewer abnormal beats, so their sensitivity rests on "
                 f"{int(d['abnormal'][few].sum())} beats in total and says little. Patient {pids.iloc[top_i]} alone accounts for "
                 f"{int(fa_col.iloc[top_i])} of {int(fa_col.sum())} false alarms, so errors are concentrated, not spread evenly.")
            st.markdown('<div class="fine">Splitting by patient tests generalization to new people; splitting by beat would leak each '
                        'patient\'s waveform shape into training. Six patients from one database do not establish broad clinical generalization.'
                        + ("" if both else " Noise-trained per-patient results need <span class='mono'>test_scores.npz</span>.")
                        + '</div>', unsafe_allow_html=True)

    # ---------------------------------------------------------------- thresholds
    with t_thr:
        with st.container(border=True):
            section("How does the classification threshold trade missed beats against false alarms?",
                    "Held-out test scores · the threshold is a model decision parameter, not a clinical standard")
            if perf["has_scores"]:
                cb_c, ca_c = perf["curves"]
                mdl = st.radio("Model", ["Noise-trained", "Clean-trained"], horizontal=True, key="thr_model")
                tag = "noise" if mdl.startswith("Noise") else "clean"
                thr_op = THR_A if tag == "noise" else THR_B
                sw = perf["sweep"]
                sw = sw[sw["model"] == tag]
                g1, g2 = st.columns(2, gap="large")
                fig = go.Figure()
                for met, colr in (("sensitivity", CRIMSON), ("specificity", EMERALD), ("precision", AMBER)):
                    fig.add_trace(go.Scatter(x=sw["threshold"], y=sw[met], mode="lines", name=met.capitalize(), line=dict(color=colr, width=1.8),
                                             hovertemplate=f"{met} %{{y:.3f}} at threshold %{{x:.2f}}<extra></extra>"))
                fig.add_vline(x=thr_op, line=dict(color=NAVY, dash="dash"), annotation_text="operating threshold", annotation_font_size=10)
                _line_layout(fig, 280, "classification threshold", "metric")
                g1.plotly_chart(fig, key="thr_sweep", config={"displayModeBar": False})
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=sw["threshold"], y=sw["fp"], name="False positives", line=dict(color=AMBER, width=1.8)))
                fig.add_trace(go.Scatter(x=sw["threshold"], y=sw["fn"], name="False negatives", line=dict(color=CRIMSON, width=1.8)))
                fig.add_vline(x=thr_op, line=dict(color=NAVY, dash="dash"))
                _line_layout(fig, 280, "classification threshold", "number of beats")
                g2.plotly_chart(fig, key="thr_err", config={"displayModeBar": False})
                readme("x-axis: the classification threshold. Left chart: sensitivity (red), specificity (green) and precision (purple) at each threshold, each 0 to 1 where higher is better. "
                       "Right chart: how many normal beats are falsely flagged (amber) and abnormal beats missed (red). The dashed line is the threshold the model actually uses. "
                       f"Conditions: the {mdl.lower()} model on the 6 held-out patients.")
                take("Raising the threshold flags fewer beats: false alarms fall and missed abnormal beats rise. Lowering it does the "
                     "opposite. Where to operate depends on the relative cost of a miss and a false alarm, which this project does not define.")
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=cb_c["fpr"], y=cb_c["tpr"], name=f"Clean-trained (AUC {cb_c['auroc']:.3f})", line=dict(color=C_BASE)))
                fig.add_trace(go.Scatter(x=ca_c["fpr"], y=ca_c["tpr"], name=f"Noise-trained (AUC {ca_c['auroc']:.3f})", line=dict(color=C_AUG)))
                fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="chance", line=dict(color="#D1D5DB", dash="dash")))
                _line_layout(fig, 300, "false positive rate", "true positive rate (sensitivity)")
                st.plotly_chart(fig, key="roc", config={"displayModeBar": False})
                readme("each point is one possible threshold. x-axis: false positive rate (share of normal beats flagged). y-axis: true positive rate (sensitivity). "
                       "A curve that hugs the top-left corner is better; the dashed diagonal is random guessing. AUC is the area under the curve (1.0 = perfect, 0.5 = chance).")
            else:
                st.info("Threshold curves, ROC and per-patient results for both models need per-beat test scores. They are not "
                        "shown because those scores have not been exported from the training notebook (`test_scores.npz`).")

    # ---------------------------------------------------------------- noise lab (inside the noise tab)
    with t_noise:
        with st.container(border=True):
            section("What does noise do to a single beat?", "Add simulated noise to a real held-out beat and watch both models")
            _dsig, _dtruth = demo_recording()
            _drec = analyze_signal(_dsig, 360.0)
            _dt = []
            for _p in _drec["peaks"]:
                _k = int(round((_p - PRE) / LEN))
                _dt.append(int(_dtruth[_k]) if 0 <= _k < len(_dtruth) and abs(_p - (_k * LEN + PRE)) < 40 else None)
            _opts = list(range(len(_drec["peaks"])))
            _bi = st.selectbox("Beat to test (from the demo recording)", _opts,
                               format_func=lambda i: f"Beat {i + 1} · annotated "
                               + {None: "unknown", 0: "normal", 1: "abnormal"}[_dt[i]],
                               help="Real held-out beats. Try a normal beat first: under heavy noise the standard model flags everything.")
            cur = dict(beat=_drec["windows"][_bi], true=_dt[_bi], title=f"Demo beat {_bi + 1}")
            sel, key_now = _bi, "lab"
            if True:
                beat, true_label = cur["beat"], cur["true"]
                a, b, c = st.columns([2, 2, 1])
                kind = a.radio("Noise type", NOISE_KINDS,
                               help="Random static = fuzz on the signal. Slow drift = baseline wandering, like breathing "
                                    "or electrode movement.")
                level = b.slider("Noise level", 0.0, 1.0, 0.2, 0.05,
                                 help="0 = clean. 1.0 = noise as strong as the heartbeat spike itself.")
                seed = c.number_input("Noise seed", 0, 999, 7, help="Change it to draw different random noise.")
                noisy = add_noise(beat, kind, level, np.random.default_rng(int(seed)))[0]
                npb, npa = float(run(sess_base, noisy)[0]), float(run(sess_aug, noisy)[0])
                wl, wr = st.columns([2.1, 1], gap="medium")
                with wl:
                    with st.container(border=True):
                        ptitle("Signal presented to model", cur["title"])
                        st.plotly_chart(fig_beat(noisy, npa, original=beat if level > 0 else None, height=290,
                                                 uirev=f"lab-{key_now}-{sel}"),
                                        key=f"lab-{key_now}-{sel}", config={"displaylogo": False})
                with wr:
                    with st.container(border=True):
                        ptitle("Diagnostic summary", f"noise {level:.2f}")
                        st.markdown(assessment_html(npb, npa, true_label, noise_index(noisy)), unsafe_allow_html=True)
                f1, f2 = sweep(beat, kind)
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=LEVELS, y=f1, name="Clean-trained", mode="lines+markers", line=dict(color=C_BASE)))
                fig.add_trace(go.Scatter(x=LEVELS, y=f2, name="Noise-trained", mode="lines+markers", line=dict(color=C_AUG)))
                fig.add_vline(x=level, line=dict(color="#94A3B8", dash="dash"))
                ideal = ("a steadier line indicates a more noise-robust model" if true_label is None else
                         ("ideal: 100% (annotated abnormal)" if true_label else "ideal: 0% (annotated normal)"))
                _line_layout(fig, 260, "noise level", "% of 20 noisy copies flagged abnormal")
                fig.update_layout(title=dict(text=f"Noise sweep for this beat · {ideal}", font=dict(size=12)))
                fig.update_yaxes(range=[-3, 103])
                st.plotly_chart(fig, key="lab_sweep")
                if level >= 0.3 and npb >= THR_B and true_label == 1:
                    st.warning("The clean-trained model is correct here by chance: under heavy noise it flags almost every beat "
                               "as abnormal. Use a normal beat, or read the sweep above.")


# ------------------------------------------------------------------ 4. information
_ppi = pd.DataFrame(R["per_patient_baseline"])
n_te_info, n_pos_info = int(_ppi["beats"].sum()), int(_ppi["abnormal"].sum())
if page == P_INFO:
    st.markdown('<div class="h-page" style="font-size:1.5rem;margin-top:16px">Model information</div>'
                '<div class="lede" style="font-size:.9rem">How the models were built, trained and evaluated.</div>', unsafe_allow_html=True)

    def _node(h, color, label, name, desc):
        return (f'<div class="node"><div class="bar" style="height:{h}px;background:{color}">{label}</div>'
                f'<div class="nm">{name}</div><div class="ds">{desc}</div></div>')
    _ln = '<div class="ln"></div>'
    st.markdown(
        '<div class="arch"><h3>Architecture: BeatCNN</h3>'
        '<div class="sub">A small 1D convolutional neural network. One heartbeat goes in, one abnormal-class score comes out. Both models share it.</div>'
        '<div class="flow">'
        + _node(30, "#8FA0B8", "1", "Input", "one beat<br>200 samples<br>(90 before, 110 after the R-peak)") + _ln
        + _node(54, "#5F8BD0", "16", "Conv block 1", "16 filters<br>BatchNorm, ReLU") + _ln
        + _node(84, "#3F73C6", "32", "Conv block 2", "32 filters<br>BatchNorm, ReLU") + _ln
        + _node(118, "#2463C5", "64", "Conv block 3", "64 filters<br>BatchNorm, ReLU") + _ln
        + _node(46, "#7A64B0", "64", "Average + dropout", "global average pool<br>over time, dropout 0.3") + _ln
        + _node(30, "#D9894B", "1", "Output", "abnormal-class score<br>(sigmoid, not calibrated)")
        + '</div><div class="chips"><span class="chip"><b>9,217</b> parameters</span><span class="chip">PyTorch, exported to <b>ONNX</b></span>'
        '<span class="chip">2 classes: normal, abnormal</span><span class="chip">same network for both models</span></div></div>',
        unsafe_allow_html=True)

    st.markdown(
        '<div class="plain">'
        '<div><h4>What the convolution blocks do</h4><p>Each block slides small filters along the heartbeat to detect shapes. Early blocks pick up simple features like slopes and spikes; '
        'later blocks combine them into patterns such as a wide QRS complex. BatchNorm steadies training and ReLU keeps only the useful signals.</p></div>'
        '<div><h4>Why the preprocessing</h4><p>A 0.5 to 40 Hz filter removes slow drift and fast jitter, and rescaling makes recordings comparable. '
        'Each beat is then cut into the same 200-sample window so the network always sees an input of the same size.</p></div>'
        '<div><h4>Why split by patient</h4><p>Beats from one person look alike. If the same patient appeared in training and testing, the score would be inflated. '
        'Here 32 patients train, 6 tune and 6 test, so test scores reflect new people.</p></div>'
        '<div><h4>How the two models differ</h4><p>Everything is identical except the training beats: the noise-trained model has random static or slow drift added to half of each batch, '
        'so it learns to ignore interference.</p></div>'
        '<div><h4>What ONNX is for</h4><p>ONNX is a portable model file. Both models were exported to small files (about 37 KB each) that run on a CPU without PyTorch, '
        'which is how this app and a small device could run them.</p></div>'
        '<div><h4>What the score means</h4><p>The output is a number from 0 to 100% for how abnormal a beat looks. It is compared with a threshold chosen on validation patients. '
        'It is a model score, not a medical probability.</p></div></div>', unsafe_allow_html=True)
    _dcols = st.columns(2, gap="medium")
    _dn = [0]

    def doc(title, body_html):
        with _dcols[_dn[0] % 2]:
            with st.container(border=True):
                st.markdown(f'<div class="h-sec" style="margin-bottom:6px">{title}</div>', unsafe_allow_html=True)
                st.markdown(body_html, unsafe_allow_html=True)
        _dn[0] += 1

    def kv(rows):
        return '<table class="dx">' + "".join(f'<tr><td class="k2">{k}</td><td>{v}</td></tr>' for k, v in rows) + "</table>"

    doc("Dataset", kv([
        ("Source", "MIT-BIH Arrhythmia Database (PhysioNet): 360 Hz, lead MLII, cardiologist-annotated beats"),
        ("Labels", "Normal: N, L, R, e, j. Abnormal: A, a, J, S, V, E, F. Paced records excluded."),
        ("Split", "By patient: 32 training, 6 validation, 6 test records. No patient appears in two splits (assertion-checked)."),
        ("Test class balance", f"{n_pos_info:,} abnormal of {n_te_info:,} beats ({n_pos_info / n_te_info:.1%}): abnormal beats are rare"),
        ("Limitations", "One database, one lead, 44 patients. Other leads, devices and populations are untested."),
    ]))
    doc("Preprocessing", kv([
        ("Filtering", "Zero-phase Butterworth bandpass, 0.5-40 Hz (removes baseline drift and high-frequency noise)"),
        ("Normalization", "Z-score per recording"),
        ("Segmentation", "200-sample window around each annotated beat. Uploaded files: beats located by a peak detector "
                         "(minimum 0.25 s apart, amplitude cutoff at half the 90th-percentile peak height), so low-amplitude beats can be missed."),
        ("Upload handling", "Resampled to 360 Hz, first 60 s analyzed, inverted traces flipped"),
    ]))
    doc("Training", kv([
        ("Optimization", "Adam, learning rate 1e-3, 15 epochs, batch size 256, class-weighted loss"),
        ("Model selection", "Best epoch by validation PR-AUC; threshold chosen on validation patients (best F1) and frozen before testing"),
        ("Clean-trained", "Trained on the filtered beats as they are"),
        ("Noise-trained", "Same architecture and settings; random static or baseline drift (level up to 0.6) added to half of each training batch"),
    ]))
    doc("Evaluation", kv([
        ("Held-out patients", "Six test patients scored once"),
        ("Metrics", "Accuracy, precision, recall, specificity, F1, PR-AUC, ROC-AUC (when per-beat scores are available)"),
        ("Noise robustness", "Simulated Gaussian noise and baseline wander added to test beats at levels 0 to 1.0, both models evaluated at fixed thresholds"),
        ("Limitations", "Six test patients and one training run per model, so differences between models carry no significance test. "
                        "Noise is simulated, not recorded from wearable sensors. Scores are not calibrated. The model does not name arrhythmias "
                        "or measure PR, QRS or QT intervals."),
    ]))
    doc("Deployment", kv([
        ("Format", "ONNX (opset 17), served here with ONNX Runtime on CPU"),
        ("File size", "37.4 KB per model"),
        ("Fidelity", "Maximum output difference versus PyTorch: 5.25e-06"),
        ("CPU speed", "PyTorch 0.336 ms per beat, ONNX Runtime 0.073 ms per beat (about 4.6× faster). Measured on a Colab CPU, not edge hardware."),
    ]))
    with st.expander("Glossary"):
        st.markdown("""
- **Sensitivity (recall):** of abnormal beats, the share flagged. **Specificity:** of normal beats, the share left unflagged. **Precision:** of flagged beats, the share that were abnormal.
- **PR-AUC / ROC-AUC:** threshold-free summaries of ranking quality; PR-AUC is more informative when the positive class is rare.
- **Threshold:** the score a beat must reach to be flagged. **Noise-trained:** trained with simulated sensor noise added.
- **SDNN:** standard deviation of beat-to-beat intervals, a simple heart-rate-variability measure. Informational only.
""")
    footer()
    st.stop()

footer()
