import json
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="AI Bubble Dashboard",
    layout="wide"
)

st.title("AI Equity Contagion & Bubble Dashboard")

st.markdown("""
### Thesis

AI stock valuations are increasingly driven by synchronized institutional flows,
ETF concentration, and thematic market contagion rather than isolated firm fundamentals.
""")

PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"

bubble_df = pd.read_csv(PROCESSED_DIR / "bubble_scores.csv")
returns_df = pd.read_csv(PROCESSED_DIR / "daily_returns.csv")

latest_score = bubble_df["bubble_score"].iloc[-1]
latest_nvda_amd_corr = bubble_df["nvda_amd_rolling_corr"].iloc[-1]
latest_smh_soxx_corr = bubble_df["smh_soxx_rolling_corr"].iloc[-1]

# ------------------------
# Top Metrics
# ------------------------

col1, col2, col3 = st.columns(3)

col1.metric(
    "Latest Bubble Score",
    round(latest_score, 2)
)

col2.metric(
    "NVDA-AMD Rolling Corr",
    round(latest_nvda_amd_corr, 2)
)

col3.metric(
    "SMH-SOXX Rolling Corr",
    round(latest_smh_soxx_corr, 2)
)

# ------------------------
# Bubble Gauge
# ------------------------

st.header("AI Bubble Risk Gauge")

fig_gauge = go.Figure(go.Indicator(
    mode="gauge+number",
    value=latest_score,
    title={"text": "AI Bubble Risk"},
    gauge={
        "axis": {"range": [0, 100]},
        "bar": {"color": "black"},
        "steps": [
            {"range": [0, 30], "color": "lightgreen"},
            {"range": [30, 60], "color": "yellow"},
            {"range": [60, 100], "color": "red"}
        ],
    }
))

st.plotly_chart(fig_gauge, width="stretch")

st.markdown("""
**Risk Interpretation**

- **0–30:** Normal market conditions  
- **30–60:** Elevated synchronization  
- **60–80:** Speculative momentum  
- **80–100:** High bubble risk  
""")

# ------------------------
# Bubble Score Over Time
# ------------------------

st.header("AI Bubble Index Over Time")

fig_bubble = px.line(
    bubble_df,
    x="Date",
    y="bubble_score",
    title="Bubble Risk Score Over Time"
)

fig_bubble.add_hline(y=30, line_dash="dash")
fig_bubble.add_hline(y=60, line_dash="dash")
fig_bubble.add_hline(y=80, line_dash="dash")

st.plotly_chart(fig_bubble, width="stretch")

# ------------------------
# Correlation Heatmap
# ------------------------

st.header("AI Stock Correlation Heatmap")

corr = returns_df.drop(columns=["Date"]).corr()

fig_heatmap = px.imshow(
    corr,
    text_auto=True,
    aspect="auto",
    color_continuous_scale="RdBu_r",
    title="Correlation Matrix of AI Stocks and ETFs"
)

st.plotly_chart(fig_heatmap, width="stretch")

# ------------------------
# NVDA vs AMD Daily Returns
# ------------------------

st.header("NVDA vs AMD Daily Returns")

fig_nvda_amd = px.line(
    returns_df,
    x="Date",
    y=["NVDA", "AMD"],
    title="NVDA vs AMD Daily Returns"
)

st.plotly_chart(fig_nvda_amd, width="stretch")

# ------------------------
# ETF Synchronization
# ------------------------

st.header("ETF Synchronization: SMH vs SOXX")

fig_etf = px.line(
    returns_df,
    x="Date",
    y=["SMH", "SOXX"],
    title="Semiconductor ETF Daily Returns"
)

st.plotly_chart(fig_etf, width="stretch")

# ------------------------
# Rolling Correlations
# ------------------------

st.header("Rolling Correlation Signals")

fig_corr = px.line(
    bubble_df,
    x="Date",
    y=[
        "nvda_amd_rolling_corr",
        "smh_soxx_rolling_corr"
    ],
    title="Rolling Correlation: NVDA-AMD vs SMH-SOXX"
)

st.plotly_chart(fig_corr, width="stretch")

# ------------------------
# Latest Interpretation
# ------------------------

st.header("Latest Market Interpretation")

if latest_score < 30:
    status = "Normal"
    explanation = "AI assets are not showing strong synchronized speculative behaviour."
elif latest_score < 60:
    status = "Elevated Synchronization"
    explanation = "AI assets are showing increased co-movement, suggesting rising thematic market concentration."
elif latest_score < 80:
    status = "Speculative Momentum"
    explanation = "AI stocks and semiconductor ETFs are moving together strongly, indicating possible contagion behaviour."
else:
    status = "High Bubble Risk"
    explanation = "AI-related equities show very high synchronization and momentum, suggesting elevated bubble-like behaviour."

st.subheader(f"Current Status: {status}")
st.write(explanation)

# ========================
# Machine Learning
# ========================

st.title("Machine Learning")

ml_metrics_path = PROCESSED_DIR / "ml_metrics.json"
if not ml_metrics_path.exists():
    st.info("ML outputs not found. Run `python run_pipeline.py --skip-download` to generate them.")
else:
    ml = json.loads(ml_metrics_path.read_text())
    preds_df = pd.read_csv(PROCESSED_DIR / "ml_predictions.csv", parse_dates=["Date"])
    importance_df = pd.read_csv(PROCESSED_DIR / "ml_feature_importance.csv")
    regimes_df = pd.read_csv(PROCESSED_DIR / "market_regimes.csv", parse_dates=["Date"])

    model_labels = {
        "baseline": "Base rate (no model)",
        "logistic": "Logistic regression",
        "gradient_boosting": "Gradient boosting",
    }

    # ------------------------
    # Stress-event probability
    # ------------------------

    st.header("AI Semiconductor Stress-Event Probability")
    st.markdown(
        f"**Target:** {ml['target']}.  \n"
        f"**Validation:** {ml['validation']} — every historical prediction below was made "
        "using only data available at the time."
    )

    latest = ml["latest_probability"]
    cols = st.columns(len(latest))
    for col, (name, prob) in zip(cols, latest.items()):
        col.metric(f"{model_labels.get(name, name)} — {ml['latest_date']}", f"{prob:.0%}")

    ml_probs = [latest[m] for m in latest if m != "baseline"]
    if max(ml_probs) - min(ml_probs) > 0.3:
        st.warning(
            "The models strongly disagree on the latest reading. Current conditions are far "
            "outside their training range, where the logistic model extrapolates linearly and "
            "tends to be overconfident. Treat the latest probability as unreliable."
        )

    weak = [m for m, v in ml["metrics"].items()
            if m != "baseline" and v["brier_skill_vs_baseline"] < 0]
    if weak:
        st.warning(
            "Out of sample, " + ", ".join(model_labels.get(m, m) for m in weak) +
            " produced less accurate probabilities than simply predicting the historical "
            "base rate (negative Brier skill). They rank risky days somewhat better than chance "
            "(ROC AUC > 0.5) but their probabilities are poorly calibrated."
        )

    # ------------------------
    # Model comparison
    # ------------------------

    st.subheader("Out-of-sample model comparison")
    metrics_table = pd.DataFrame(ml["metrics"]).T.rename(index=model_labels)
    metrics_table.columns = [
        "ROC AUC", "PR AUC", "Brier score", "Brier skill vs base rate",
        "Event rate in top 20% of predictions",
    ]
    st.dataframe(metrics_table.style.format("{:.3f}"), width="stretch")
    st.caption(
        f"{ml['n_oos_predictions']} out-of-sample days, {ml['oos_period'][0]} to "
        f"{ml['oos_period'][1]}; actual event rate {ml['oos_event_rate']:.1%}. "
        "Higher is better for AUC and skill; lower is better for Brier."
    )

    # ------------------------
    # Probability over time
    # ------------------------

    st.subheader("Predicted probability vs realized stress events")
    wf = preds_df[preds_df["split"] == "walk_forward"]
    fig_prob = go.Figure()
    for name in ["logistic", "gradient_boosting", "baseline"]:
        fig_prob.add_trace(go.Scatter(
            x=preds_df["Date"], y=preds_df[f"p_{name}"],
            mode="lines", name=model_labels[name],
        ))
    events = wf[wf["target"] == 1]
    fig_prob.add_trace(go.Scatter(
        x=events["Date"], y=[1.02] * len(events), mode="markers",
        marker={"symbol": "line-ns-open", "size": 10, "color": "red"},
        name="Stress event followed",
    ))
    live_start = preds_df.loc[preds_df["split"] == "live", "Date"].min()
    if pd.notna(live_start):
        fig_prob.add_vrect(
            x0=live_start, x1=preds_df["Date"].max(), opacity=0.1, line_width=0,
            fillcolor="grey", annotation_text="outcome not known yet",
        )
    fig_prob.update_layout(yaxis_title="Probability", yaxis_range=[0, 1.05])
    st.plotly_chart(fig_prob, width="stretch")

    # ------------------------
    # Feature importance
    # ------------------------

    st.subheader("What drives the gradient-boosting model")
    fig_imp = px.bar(
        importance_df.sort_values("permutation_importance_auc"),
        x="permutation_importance_auc", y="feature", orientation="h",
        labels={"permutation_importance_auc": "Drop in ROC AUC when shuffled", "feature": ""},
    )
    st.plotly_chart(fig_imp, width="stretch")
    st.caption("Permutation importance averaged over the walk-forward test folds.")

    # ------------------------
    # Market regimes
    # ------------------------

    st.header("Market Regimes (Gaussian Mixture)")
    st.caption(
        "Descriptive and in-sample: the mixture is fitted on the full history, so past "
        "labels use information from later dates. Use it to read history, not as a forecast."
    )

    current = regimes_df.iloc[-1]
    st.metric(
        f"Current regime — {current['Date'].date()}",
        current["regime"],
        help=f"Model confidence {current['regime_confidence']:.0%}",
    )

    fig_reg = px.scatter(
        regimes_df, x="Date", y="smh_close", color="regime",
        labels={"smh_close": "SMH close"},
    )
    fig_reg.update_traces(marker={"size": 4})
    st.plotly_chart(fig_reg, width="stretch")

    profile = regimes_df.groupby("regime").agg(
        days=("regime", "size"),
        avg_semis_corr=("semis_avg_corr_30", "mean"),
        absorption_ratio=("absorption_ratio_60", "mean"),
        smh_volatility=("smh_vol_20", "mean"),
        smh_60d_return=("smh_ret_60", "mean"),
        next_20d_stress_rate=("fwd_stress_event", "mean"),
    )
    st.dataframe(profile.style.format("{:.3f}", subset=profile.columns[1:]),
                 width="stretch")

# ------------------------
# Project Summary
# ------------------------

st.header("Project Summary")

st.markdown("""
This dashboard investigates whether AI-related equities move as a synchronized market theme.

The analysis focuses on:

1. **NVIDIA shock events**
2. **AMD and semiconductor stock reactions**
3. **ETF synchronization through SMH and SOXX**
4. **Rolling correlation patterns**
5. **Bubble risk scoring**

The goal is not to predict stock prices, but to identify whether AI-linked equities display
contagion-like behaviour associated with speculative market concentration.
""")