"""
FraudShield - fraud monitoring dashboard.   Run:  streamlit run app.py   (after `python train.py`)
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

MODEL_PATH, METRICS_PATH = "models/fraud_model.pkl", "models/metrics.json"
DATA_CANDIDATES = ["data/creditcard.csv", "data/sample_transactions.csv"]

INK, ACCENT, MUTED, GRID = "#1B2440", "#2B3A67", "#5F6B85", "#E1E5EE"
RISK_COLORS = {"Low": "#3C8D7A", "Medium": "#E0A030", "High": "#C0392B"}
RISK_ORDER = ["Low", "Medium", "High"]

st.set_page_config(page_title="FraudShield", page_icon="🛡️", layout="wide")
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap');
html, body, [class*="css"], .stApp { font-family: 'IBM Plex Sans', sans-serif; }
.block-container { padding-top: 2rem; max-width: 1400px; }
h1 { font-weight: 600; letter-spacing: -0.02em; margin-bottom: 0; }
.fs-sub { color:#5F6B85; margin:0 0 1.2rem 0; }
.kpi { background:#fff; border:1px solid #E1E5EE; border-radius:8px; padding:16px 18px; height:100%; }
.kpi .label { color:#5F6B85; font-size:0.85rem; }
.kpi .value { font-size:1.9rem; font-weight:600; line-height:1.2; color:#1B2440; }
.kpi .note { color:#5F6B85; font-size:0.8rem; margin-top:2px; }
.kpi.high { border-left:4px solid #C0392B; } .kpi.medium { border-left:4px solid #E0A030; }
.kpi.low { border-left:4px solid #3C8D7A; } .kpi.base { border-left:4px solid #2B3A67; }
.section { font-weight:600; font-size:1.05rem; margin:0.4rem 0 0.2rem 0; }
.caption { color:#5F6B85; font-size:0.85rem; margin-bottom:0.4rem; }
.notice { background:#FFF6E0; border:1px solid #F0D9A0; border-radius:8px; padding:10px 14px; margin-bottom:1rem; font-size:0.9rem; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None


@st.cache_data
def load_metrics():
    if not os.path.exists(METRICS_PATH):
        return None
    with open(METRICS_PATH) as f:
        return json.load(f)


@st.cache_data(show_spinner="Scoring transactions...")
def score(df: pd.DataFrame, _pipeline, feature_cols):
    return _pipeline.predict_proba(df[feature_cols])[:, 1]


def layout(fig, height=320):
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(family="IBM Plex Sans, sans-serif", color=INK, size=12),
                      legend=dict(orientation="h", y=-0.18))
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def kpi(col, label, value, note="", kind="base"):
    col.markdown(f'<div class="kpi {kind}"><div class="label">{label}</div><div class="value">{value}</div>'
                 f'<div class="note">{note}</div></div>', unsafe_allow_html=True)


bundle, metrics = load_model(), load_metrics()
if bundle is None:
    st.error("Model not found. Run `python train.py` first, then reload this page.")
    st.stop()
pipeline, feature_cols, tuned_thr = bundle["pipeline"], bundle["feature_columns"], float(bundle["threshold"])

# ---------------------------------------------------------------- sidebar
st.sidebar.markdown("### Data")
upload = st.sidebar.file_uploader("Upload transactions CSV", type="csv",
                                  help="Needs Time, V1-V28 and Amount. A Class column (0/1) is optional and is used only to check results.")
if upload is not None:
    raw, src_name = pd.read_csv(upload), upload.name
else:
    path = next((p for p in DATA_CANDIDATES if os.path.exists(p)), None)
    if path is None:
        st.error("No data found. Upload a CSV, or run `python train.py` to create sample data.")
        st.stop()
    raw, src_name = pd.read_csv(path), path
missing = [c for c in feature_cols if c not in raw.columns]
if missing:
    st.error(f"The CSV is missing required columns: {', '.join(missing)}")
    st.stop()

df = raw.copy()
df.insert(0, "TransactionID", [f"TXN-{i+1:06d}" for i in range(len(df))])
df["FraudScore"] = score(df, pipeline, feature_cols)
has_label = "Class" in df.columns

st.sidebar.markdown("### Alert settings")
thr = st.sidebar.slider("Fraud alert threshold", 0.01, 0.999, min(tuned_thr, 0.999), 0.001, format="%.3f",
                        help="Scores at or above this are flagged as potential fraud. The default was tuned on validation data.")
med = st.sidebar.slider("Review band starts at", 0.01, float(max(thr - 0.001, 0.02)), float(min(max(thr * 0.5, 0.01), thr - 0.001)), 0.01, format="%.2f",
                        help="Scores between this value and the alert threshold are Medium risk.")
currency = st.sidebar.text_input("Currency symbol", value="₹")

df["Risk"] = np.where(df["FraudScore"] >= thr, "High", np.where(df["FraudScore"] >= med, "Medium", "Low"))
df["Prediction"] = np.where(df["FraudScore"] >= thr, "Potential Fraud", "Genuine")
df["Hour"] = ((df["Time"] // 3600) % 24).astype(int)

# ---------------------------------------------------------------- header
st.markdown("# FraudShield")
st.markdown('<p class="fs-sub">Monitor card transactions, see which ones need review first, and how much money is involved.</p>', unsafe_allow_html=True)
if metrics and metrics.get("data_source", "").startswith("Synthetic"):
    st.markdown('<div class="notice"><b>Demo mode.</b> The model was trained on synthetic sample data, not real transactions. '
                'Put the Kaggle <code>creditcard.csv</code> in the <code>data</code> folder and run <code>python train.py</code> again for real results.</div>',
                unsafe_allow_html=True)

n = len(df)
cnt = df["Risk"].value_counts().reindex(RISK_ORDER, fill_value=0)
flagged = df[df["Prediction"] == "Potential Fraud"]
c = st.columns(5)
kpi(c[0], "Transactions analysed", f"{n:,}", src_name)
kpi(c[1], "Potential fraud", f"{len(flagged):,}", f"{len(flagged)/n:.2%} of transactions", "high")
kpi(c[2], "Needs review (Medium)", f"{cnt['Medium']:,}", "below alert threshold", "medium")
kpi(c[3], "Amount in flagged transactions", f"{currency}{flagged['Amount'].sum():,.0f}", "sum of flagged amounts", "high")
kpi(c[4], "Genuine", f"{n-len(flagged):,}", f"{1-len(flagged)/n:.2%} of transactions", "low")
st.write("")

t_over, t_susp, t_check, t_model = st.tabs(["Overview", "Suspicious transactions", "Check a transaction", "Model performance"])

# ---------------------------------------------------------------- overview
with t_over:
    a, b, c3 = st.columns([1, 1.2, 1.2])
    with a:
        st.markdown('<div class="section">Risk distribution</div>', unsafe_allow_html=True)
        fig = go.Figure(go.Pie(labels=cnt.index, values=cnt.values, hole=0.62, sort=False,
                               marker=dict(colors=[RISK_COLORS[r] for r in cnt.index]), textinfo="percent",
                               hovertemplate="%{label}: %{value:,} transactions<extra></extra>"))
        fig.add_annotation(text=f"<b>{n:,}</b><br>transactions", showarrow=False, font=dict(size=14))
        st.plotly_chart(layout(fig), width="stretch")
    with b:
        st.markdown('<div class="section">Flagged transactions by hour of day</div>', unsafe_allow_html=True)
        st.markdown('<div class="caption">Hour is calculated from the Time column (seconds since the first transaction).</div>', unsafe_allow_html=True)
        g = flagged.groupby("Hour").size().reindex(range(24), fill_value=0)
        fig = go.Figure(go.Bar(x=g.index, y=g.values, marker_color=RISK_COLORS["High"], hovertemplate="Hour %{x}: %{y} flagged<extra></extra>"))
        fig.update_xaxes(title="Hour of day", dtick=2)
        st.plotly_chart(layout(fig, 300), width="stretch")
    with c3:
        st.markdown('<div class="section">Fraud score distribution</div>', unsafe_allow_html=True)
        st.markdown('<div class="caption">Most transactions score near zero, so the count axis is logarithmic.</div>', unsafe_allow_html=True)
        h, edges = np.histogram(df["FraudScore"], bins=40, range=(0, 1))
        fig = go.Figure(go.Bar(x=(edges[:-1] + edges[1:]) / 2, y=h, marker_color=ACCENT, width=0.024))
        for t in (med, thr):
            fig.add_vline(x=t, line_dash="dash", line_color=MUTED)
        fig.update_yaxes(type="log", title="Transactions")
        fig.update_xaxes(title="Fraud score")
        st.plotly_chart(layout(fig, 300), width="stretch")

    d, e = st.columns(2)
    with d:
        st.markdown('<div class="section">Transaction amount: genuine vs flagged</div>', unsafe_allow_html=True)
        st.markdown('<div class="caption">A high amount alone does not mean fraud; the model uses all features.</div>', unsafe_allow_html=True)
        fig = go.Figure()
        for lab, col_ in [("Genuine", ACCENT), ("Potential Fraud", RISK_COLORS["High"])]:
            s = df.loc[df["Prediction"] == lab, "Amount"]
            if len(s):
                fig.add_trace(go.Box(y=s.clip(lower=0.01), name=lab, marker_color=col_, boxpoints=False))
        fig.update_yaxes(type="log", title=f"Amount ({currency}, log scale)")
        st.plotly_chart(layout(fig, 320), width="stretch")
    with e:
        st.markdown('<div class="section">Amount by risk band</div>', unsafe_allow_html=True)
        g = df.groupby("Risk")["Amount"].sum().reindex(RISK_ORDER, fill_value=0)
        fig = go.Figure(go.Bar(x=g.index, y=g.values, marker_color=[RISK_COLORS[r] for r in g.index],
                               text=[f"{currency}{v:,.0f}" for v in g.values], textposition="outside"))
        fig.update_yaxes(range=[0, max(1, g.max() * 1.15)])
        st.plotly_chart(layout(fig, 320), width="stretch")

    if has_label:
        st.markdown('<div class="section">Check against the Class column in your file</div>', unsafe_allow_html=True)
        tp = int(((df["Prediction"] == "Potential Fraud") & (df["Class"] == 1)).sum())
        fp = int(((df["Prediction"] == "Potential Fraud") & (df["Class"] == 0)).sum())
        fn = int(((df["Prediction"] == "Genuine") & (df["Class"] == 1)).sum())
        k = st.columns(3)
        kpi(k[0], "Fraud caught", f"{tp:,}", f"of {tp+fn:,} labelled fraud", "low")
        kpi(k[1], "Fraud missed", f"{fn:,}", "labelled fraud not flagged", "high")
        kpi(k[2], "False alarms", f"{fp:,}", "genuine but flagged", "medium")
        st.caption("If this file was part of the training data, these numbers look better than they would on new transactions.")

# ---------------------------------------------------------------- suspicious table
with t_susp:
    pick = st.multiselect("Risk level", ["High", "Medium"], default=["High"])
    q = st.text_input("Search by transaction ID", placeholder="e.g. TXN-000123")
    t = df[df["Risk"].isin(pick)]
    if q:
        t = t[t["TransactionID"].str.contains(q.strip(), case=False)]
    t = t.sort_values("FraudScore", ascending=False)
    cols = ["TransactionID", "FraudScore", "Risk", "Prediction", "Amount", "Time", "Hour"] + (["Class"] if has_label else [])
    st.caption(f"{len(t):,} transactions (table shows the top 1,000 by score; the download has all of them). "
               "Transaction IDs are row numbers made by this app, not bank references.")
    shown = t[cols].head(1000).copy()
    shown["FraudScore"] = shown["FraudScore"] * 100
    st.dataframe(shown, hide_index=True, width="stretch", height=480, column_config={
        "FraudScore": st.column_config.ProgressColumn("Fraud score", format="%.1f%%", min_value=0, max_value=100),
        "Amount": st.column_config.NumberColumn(f"Amount ({currency})", format="%.2f"),
        "Time": "Time (s)", "Class": "Actual class"})
    st.download_button("Download this list as CSV", t[cols].to_csv(index=False).encode("utf-8"), "fraudshield_report.csv", "text/csv")

# ---------------------------------------------------------------- check one
with t_check:
    st.markdown('<div class="section">Score one transaction</div>', unsafe_allow_html=True)
    st.markdown('<div class="caption">Pick a transaction, change its amount or time, and see how the score responds. '
                'V1-V28 are anonymised model features, so they keep the values of the transaction you pick.</div>', unsafe_allow_html=True)
    order = df.sort_values("FraudScore", ascending=False)["TransactionID"].head(300).tolist()
    pick1 = st.selectbox("Transaction (highest scores first)", order)
    base = df.loc[df["TransactionID"] == pick1, feature_cols].iloc[0].copy()
    l, r = st.columns([1.3, 1])
    with l:
        amt = st.number_input(f"Amount ({currency})", 0.0, 1_000_000.0, float(base["Amount"]), 10.0)
        hr = st.slider("Hour of day", 0, 23, int((base["Time"] // 3600) % 24))
    row = base.copy()
    row["Amount"] = amt
    row["Time"] = base["Time"] - ((base["Time"] // 3600) % 24) * 3600 + hr * 3600
    p = float(pipeline.predict_proba(pd.DataFrame([row])[feature_cols])[0, 1])
    band = "High" if p >= thr else ("Medium" if p >= med else "Low")
    with r:
        fig = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number=dict(suffix="%", font=dict(size=42)),
                                     gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=INK, thickness=0.22),
                                                steps=[dict(range=[0, med * 100], color="#D3EAE3"),
                                                       dict(range=[med * 100, thr * 100], color="#F6E2B8"),
                                                       dict(range=[thr * 100, 100], color="#F0C4BB")])))
        st.plotly_chart(layout(fig, 260), width="stretch")
        st.markdown(f"**{band} risk.** A model score is a reason to review, not proof of fraud.")

# ---------------------------------------------------------------- model performance
with t_model:
    if not metrics:
        st.info("Run `python train.py` to generate model metrics.")
    else:
        best, m = metrics["best_model"], metrics["results"][metrics["best_model"]]
        st.markdown(f'<div class="section">Selected model: {best}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="caption">Chosen by validation PR-AUC; alert threshold {metrics["threshold"]:.3f} tuned on validation data. '
                    f'Scores below come from {metrics["n_test"]:,} held-out test transactions '
                    f'({metrics["fraud_rate"]:.2%} fraud overall). Accuracy is left out on purpose: with so little fraud it is misleading.</div>',
                    unsafe_allow_html=True)
        k = st.columns(4)
        for col, (lab, key) in zip(k, [("Precision", "precision"), ("Recall", "recall"), ("F1 score", "f1"), ("PR-AUC", "pr_auc")]):
            kpi(col, lab, f"{m[key]:.2f}")
        st.write("")
        x, y_, z = st.columns([1.2, 1, 1.2])
        with x:
            st.markdown('<div class="section">Model comparison</div>', unsafe_allow_html=True)
            names = list(metrics["results"])
            fig = go.Figure()
            for key, lab, colr in [("precision", "Precision", ACCENT), ("recall", "Recall", RISK_COLORS["High"]), ("pr_auc", "PR-AUC", "#8A96B5")]:
                fig.add_bar(name=lab, x=names, y=[metrics["results"][nm][key] for nm in names], marker_color=colr)
            fig.update_layout(barmode="group")
            fig.update_yaxes(range=[0, 1])
            st.plotly_chart(layout(fig, 320), width="stretch")
        with y_:
            st.markdown('<div class="section">Confusion matrix (test set)</div>', unsafe_allow_html=True)
            cm = metrics["confusion"]
            z_ = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
            fig = go.Figure(go.Heatmap(z=np.log1p(z_), x=["Predicted genuine", "Predicted fraud"], y=["Actually genuine", "Actually fraud"],
                                       colorscale=[[0, "#EEF0F6"], [1, ACCENT]], showscale=False, text=z_, texttemplate="%{text}",
                                       textfont=dict(size=18), hoverinfo="skip"))
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(layout(fig, 320), width="stretch")
        with z:
            st.markdown('<div class="section">Precision-recall curve</div>', unsafe_allow_html=True)
            fig = go.Figure(go.Scatter(x=metrics["pr_curve"]["recall"], y=metrics["pr_curve"]["precision"], mode="lines",
                                       line=dict(color=ACCENT, width=3)))
            fig.add_hline(y=metrics["fraud_rate"], line_dash="dash", line_color=MUTED, annotation_text="Random guessing")
            fig.update_xaxes(title="Recall", range=[0, 1])
            fig.update_yaxes(title="Precision", range=[0, 1.02])
            st.plotly_chart(layout(fig, 320), width="stretch")
        st.markdown('<div class="section">Most influential features</div>', unsafe_allow_html=True)
        st.markdown('<div class="caption">V1-V28 are anonymised, so they show which signals matter, not what they mean in the real world.</div>', unsafe_allow_html=True)
        imp = pd.DataFrame(metrics["importance"]).sort_values("importance")
        st.plotly_chart(layout(go.Figure(go.Bar(x=imp["importance"], y=imp["feature"], orientation="h", marker_color=ACCENT)), 380), width="stretch")

st.caption("Educational project. A fraud score is a model estimate and must not be used to approve or decline real payments.")
