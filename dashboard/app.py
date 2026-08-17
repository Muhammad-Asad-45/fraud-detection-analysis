import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Fraud Monitoring Dashboard", page_icon=":material/security:", layout="wide")

REVIEW_COST = 5.0


@st.cache_data
def load_data():
    return pd.read_csv("reports/test_predictions.csv")


df = load_data()

st.title("Fraud Monitoring Dashboard")
st.caption(
    "Interactive view over the held-out test set (85,119 transactions) from the "
    "[credit card fraud analysis](https://github.com/Muhammad-Asad-45/fraud-detection-analysis) — "
    "move the threshold slider to see the real cost trade-off change live."
)

threshold = st.sidebar.slider("Flagging threshold", 0.01, 0.99, 0.08, 0.01)
st.sidebar.caption("Transactions with fraud probability at or above this score get flagged for review.")

df["flagged"] = df["fraud_probability"] >= threshold
tp = df[(df["flagged"]) & (df["actual_class"] == 1)]
fp = df[(df["flagged"]) & (df["actual_class"] == 0)]
fn = df[(~df["flagged"]) & (df["actual_class"] == 1)]

prevented_loss = tp["Amount"].sum()
review_costs = len(fp) * REVIEW_COST
missed_loss = fn["Amount"].sum()
net_value = prevented_loss - review_costs - missed_loss

k1, k2, k3, k4 = st.columns(4)
k1.metric("Transactions flagged", f"{df['flagged'].sum():,}", f"{df['flagged'].mean()*100:.2f}% of volume")
k2.metric("Fraud caught", f"{len(tp)} of {df['actual_class'].sum()}", f"{len(tp)/df['actual_class'].sum()*100:.1f}% recall")
k3.metric("False alarms", f"{len(fp):,}", f"${review_costs:,.0f} review cost")
k4.metric("Net value", f"${net_value:,.0f}", f"missed fraud: ${missed_loss:,.0f}")

st.divider()

col_a, col_b = st.columns(2)
with col_a:
    st.subheader("Fraud probability distribution")
    fig = px.histogram(df, x="fraud_probability", color="actual_class", nbins=50, log_y=True,
                        color_discrete_map={0: "#8aa3a3", 1: "#B0402E"},
                        labels={"actual_class": "Actual", "fraud_probability": "Predicted fraud probability"})
    fig.add_vline(x=threshold, line_dash="dash", line_color="#1B6B6B", annotation_text="Threshold")
    st.plotly_chart(fig, use_container_width=True)

with col_b:
    st.subheader("Cost trade-off across thresholds")
    sweep = []
    for t in [i / 100 for i in range(1, 100)]:
        flag = df["fraud_probability"] >= t
        tp_t = df[flag & (df["actual_class"] == 1)]["Amount"].sum()
        fp_t = (flag & (df["actual_class"] == 0)).sum() * REVIEW_COST
        fn_t = df[~flag & (df["actual_class"] == 1)]["Amount"].sum()
        sweep.append({"threshold": t, "net_value": tp_t - fp_t - fn_t})
    sweep_df = pd.DataFrame(sweep)
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=sweep_df["threshold"], y=sweep_df["net_value"], mode="lines", line=dict(color="#1B6B6B", width=2)))
    fig2.add_vline(x=threshold, line_dash="dash", line_color="#B0402E")
    fig2.update_layout(xaxis_title="Threshold", yaxis_title="Net value ($)")
    st.plotly_chart(fig2, use_container_width=True)

st.divider()
st.subheader("Highest-risk flagged transactions")
review_queue = df[df["flagged"]].sort_values("fraud_probability", ascending=False).head(25)
review_queue = review_queue[["Amount", "hour_of_day", "fraud_probability", "actual_class"]].rename(
    columns={"actual_class": "was_actually_fraud"}
)
review_queue["was_actually_fraud"] = review_queue["was_actually_fraud"].map({1: "Yes", 0: "No"})
st.dataframe(review_queue, use_container_width=True, hide_index=True)

st.caption("Data: ULB Credit Card Fraud Detection dataset (Dal Pozzolo et al., 2015), via OpenML.")
