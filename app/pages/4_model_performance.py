import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from common import page_setup
from sklearn.metrics import precision_recall_curve

from src import config

page_setup("Model Performance", "📈")
from common import load_results  # noqa: E402

results = load_results()
if "supervised" not in results:
    st.error("No model results found. Run: python -m src.pipeline --retrain")
    st.stop()
sup, iforest, risk = results["supervised"], results.get("isolation_forest", {}), results.get("risk_scoring", {})
split = sup["split"]

st.info(
    f"**Evaluation design.** Time-based split: train on 2025 ({split['train']:,} invoices), choose models and "
    f"thresholds on Q1 2026 ({split['validation']:,}), report results once on the untouched Q2 2026 test quarter "
    f"({split['test']:,} invoices, {split['test_anomalies']} synthetic anomalies). "
    "Scores are high because the anomalies are synthetic and rule-generated: they show the pipeline works, "
    "not real-world fraud detection performance."
)

st.subheader("Model comparison")
rows = []
for c in sup["comparison"]:
    t = sup["test"][c["model"]]
    rows.append({"Model": c["model"], "Validation PR-AUC": c["val_pr_auc"], "Test PR-AUC": t["pr_auc"],
                 "Test precision": t["precision"], "Test recall": t["recall"], "Test F1": t["f1"],
                 "False positive rate": t["false_positive_rate"], "False negative rate": t["false_negative_rate"],
                 "Threshold": c["threshold"], "Tuned parameters": str(c["best_params"])})
if iforest:
    t = iforest["test"]
    rows.append({"Model": "Isolation Forest (unsupervised)", "Validation PR-AUC": iforest["validation"]["pr_auc"],
                 "Test PR-AUC": t["pr_auc"], "Test precision": t["precision"], "Test recall": t["recall"],
                 "Test F1": t["f1"], "False positive rate": t["false_positive_rate"],
                 "False negative rate": t["false_negative_rate"], "Threshold": None,
                 "Tuned parameters": str(iforest["settings"])})
table = pd.DataFrame(rows)
st.dataframe(table.style.format({c: "{:.3f}" for c in table.columns if table[c].dtype == float}, na_rep="-"),
             hide_index=True, width="stretch")
st.caption(f"Selected model: **{sup['best_model']}** (highest validation PR-AUC). Accuracy is not shown on "
           "purpose: with 5 % anomalies, a model that flags nothing is 95 % accurate.")

predictions = pd.read_csv(config.PROJECT_ROOT / "reports" / "test_predictions.csv")
models = [c.removeprefix("score_") for c in predictions.columns if c.startswith("score_")]

left, right = st.columns(2)
with left:
    st.subheader("Precision-recall curves (test)")
    fig = go.Figure()
    for m in models:
        p, r, _ = precision_recall_curve(predictions["anomaly_indicator"], predictions[f"score_{m}"])
        fig.add_scatter(x=r, y=p, mode="lines", name=m)
    fig.add_hline(y=predictions["anomaly_indicator"].mean(), line_dash="dot", annotation_text="random")
    fig.update_layout(height=380, xaxis_title="Recall", yaxis_title="Precision", margin=dict(t=10, b=0),
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")
with right:
    st.subheader("Confusion matrix (test)")
    model = st.selectbox("Model", models, index=models.index(sup["best_model"]))
    default = next(c["threshold"] for c in sup["comparison"] if c["model"] == model)
    threshold = st.slider("Decision threshold", 0.05, 0.95, float(round(default, 2)), 0.01,
                          help="Chosen on validation data to maximise F1. Move it to see the trade-off.")
    y, flag = predictions["anomaly_indicator"], predictions[f"score_{model}"] >= threshold
    matrix = pd.crosstab(y.map({0: "normal", 1: "anomaly"}), flag.map({False: "not flagged", True: "flagged"})
                         ).reindex(index=["normal", "anomaly"], columns=["not flagged", "flagged"], fill_value=0)
    fig = px.imshow(matrix, text_auto=True, color_continuous_scale="Blues",
                    labels=dict(x="Model decision", y="Synthetic label", color="Invoices"))
    fig.update_layout(height=300, margin=dict(t=10, b=0), coloraxis_showscale=False)
    st.plotly_chart(fig, width="stretch")
    tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
    fn = int((~flag & (y == 1)).sum())
    st.caption(f"Precision {tp / max(tp + fp, 1):.1%} · recall {tp / max(tp + fn, 1):.1%} · "
               f"{fp} normal invoices flagged · {fn} anomalies missed")

left, right = st.columns(2)
with left:
    st.subheader("Feature importance (SHAP, test)")
    shap_path = config.PROJECT_ROOT / "reports" / "shap_importance.csv"
    if shap_path.exists():
        imp = pd.read_csv(shap_path).head(12).iloc[::-1]
        fig = px.bar(imp, x="mean_abs_shap", y="description", orientation="h",
                     labels={"mean_abs_shap": "Mean |SHAP value|", "description": ""})
        fig.update_layout(height=420, margin=dict(t=10, b=0))
        st.plotly_chart(fig, width="stretch")
with right:
    st.subheader("Detection by anomaly scenario (test)")
    recall = pd.DataFrame({m: sup["test"][m]["recall_by_type"] for m in sup["test"]})
    if iforest:
        recall["Isolation Forest"] = pd.Series(iforest["test_recall_by_type"])
    fig = px.imshow(recall.fillna(0), text_auto=".0%", color_continuous_scale="Greens", zmin=0, zmax=1,
                    aspect="auto")
    fig.update_layout(height=420, margin=dict(t=10, b=0), coloraxis_showscale=False)
    st.plotly_chart(fig, width="stretch")

st.subheader("Risk score thresholds (test quarter)")
if risk:
    th = pd.DataFrame(risk["test_thresholds"])
    cfg = risk["config"]
    fig = go.Figure()
    fig.add_scatter(x=th["threshold"], y=th["precision"], name="Precision", mode="lines+markers")
    fig.add_scatter(x=th["threshold"], y=th["recall"], name="Recall", mode="lines+markers")
    fig.add_bar(x=th["threshold"], y=th["share_reviewed"], name="Share of invoices to review", opacity=0.3)
    for t, name in [(cfg["review_threshold"], "Review"), (cfg["high_risk_threshold"], "High risk")]:
        fig.add_vline(x=t, line_dash="dash", annotation_text=name)
    fig.update_layout(height=360, margin=dict(t=10, b=0), xaxis_title="Risk score threshold",
                      legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, width="stretch")
    st.caption("The risk score is a transparent points system, not a probability. Thresholds are set in "
               "`src/risk_scoring.py` (RiskConfig) and re-evaluated with `python -m src.pipeline`.")

with st.expander("Isolation Forest experiments (validation quarter)"):
    exp_path = config.PROJECT_ROOT / "reports" / "isolation_forest_experiments.csv"
    if exp_path.exists():
        st.dataframe(pd.read_csv(exp_path), hide_index=True, width="stretch")
