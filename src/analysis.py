import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from xgboost import XGBClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_recall_curve, roc_curve,
    confusion_matrix, f1_score,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "processed" / "creditcard_clean.csv"
FIG_DIR = ROOT / "reports" / "figures"
METRICS_PATH = ROOT / "reports" / "metrics.json"

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 130
plt.rcParams["savefig.bbox"] = "tight"

SEED = 42
V_COLS = [f"V{i}" for i in range(1, 29)]
FEATURES = V_COLS + ["Amount", "hour_of_day"]


def fig_class_imbalance(df, insights):
    counts = df["Class"].value_counts()
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.bar(["Legitimate", "Fraud"], counts.values, color=["#1B6B6B", "#B0402E"])
    ax.set_yscale("log")
    ax.set_ylabel("Count (log scale)")
    ax.set_title("Class imbalance: fraud is 0.17% of transactions")
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom")
    fig.savefig(FIG_DIR / "01_class_imbalance.png")
    plt.close(fig)
    insights["fraud_rate_pct"] = round(df["Class"].mean() * 100, 4)
    insights["n_fraud"] = int(df["Class"].sum())
    insights["n_legit"] = int((df["Class"] == 0).sum())


def fig_amount_by_class(df, insights):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for cls, label, color, ax in [(0, "Legitimate", "#1B6B6B", axes[0]), (1, "Fraud", "#B0402E", axes[1])]:
        sub = df[df["Class"] == cls]["Amount"]
        ax.hist(sub.clip(upper=sub.quantile(0.99)), bins=50, color=color)
        ax.set_title(f"{label} (median ${sub.median():.2f})")
        ax.set_xlabel("Amount ($, clipped at 99th pct)")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "02_amount_distribution.png")
    plt.close(fig)
    insights["median_amount_legit"] = round(df[df["Class"] == 0]["Amount"].median(), 2)
    insights["median_amount_fraud"] = round(df[df["Class"] == 1]["Amount"].median(), 2)
    insights["mean_amount_legit"] = round(df[df["Class"] == 0]["Amount"].mean(), 2)
    insights["mean_amount_fraud"] = round(df[df["Class"] == 1]["Amount"].mean(), 2)


def fig_hourly_pattern(df, insights):
    hourly = df.groupby("hour_of_day")["Class"].agg(["mean", "count", "sum"])
    hourly["fraud_rate_pct"] = hourly["mean"] * 100

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].bar(hourly.index, hourly["count"], color="#8aa3a3")
    axes[0].set_title("Transaction volume by hour of day")
    axes[0].set_xlabel("Hour of day (0-23)")
    axes[0].set_ylabel("Transaction count")

    axes[1].bar(hourly.index, hourly["fraud_rate_pct"], color="#B0402E")
    axes[1].set_title("Fraud rate by hour of day")
    axes[1].set_xlabel("Hour of day (0-23)")
    axes[1].set_ylabel("Fraud rate (%)")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "03_hourly_pattern.png")
    plt.close(fig)

    insights["peak_fraud_rate_hour"] = int(hourly["fraud_rate_pct"].idxmax())
    insights["peak_fraud_rate_pct"] = round(hourly["fraud_rate_pct"].max(), 3)
    insights["lowest_volume_hour"] = int(hourly["count"].idxmin())
    insights["overall_fraud_rate_pct"] = round(df["Class"].mean() * 100, 4)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    insights = {}

    fig_class_imbalance(df, insights)
    fig_amount_by_class(df, insights)
    fig_hourly_pattern(df, insights)

    X = df[FEATURES]
    y = df["Class"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)

    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[["Amount", "hour_of_day"]] = scaler.fit_transform(X_train[["Amount", "hour_of_day"]])
    X_test_scaled[["Amount", "hour_of_day"]] = scaler.transform(X_test[["Amount", "hour_of_day"]])

    models = {
        "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
        "random_forest": RandomForestClassifier(n_estimators=300, max_depth=12, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
        "xgboost": XGBClassifier(
            n_estimators=400, max_depth=5, learning_rate=0.05,
            scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
            eval_metric="aucpr", random_state=SEED,
        ),
    }

    results = {}
    proba_by_model = {}
    fitted = {}
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        fitted[name] = model
        proba = model.predict_proba(X_test_scaled)[:, 1]
        proba_by_model[name] = proba
        results[name] = {
            "roc_auc": round(roc_auc_score(y_test, proba), 4),
            "pr_auc": round(average_precision_score(y_test, proba), 4),
        }
        print(name, results[name])

    iso = IsolationForest(n_estimators=300, contamination=y_train.mean(), random_state=SEED, n_jobs=-1)
    iso.fit(X_train_scaled)
    iso_scores = -iso.score_samples(X_test_scaled)
    results["isolation_forest_unsupervised"] = {
        "roc_auc": round(roc_auc_score(y_test, iso_scores), 4),
        "pr_auc": round(average_precision_score(y_test, iso_scores), 4),
    }
    print("isolation_forest_unsupervised", results["isolation_forest_unsupervised"])

    best_name = max(models.keys(), key=lambda k: results[k]["pr_auc"])
    best_proba = proba_by_model[best_name]
    print(f"\nBest supervised model by PR-AUC: {best_name}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for name, proba in proba_by_model.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={results[name]['roc_auc']:.3f})")
        prec, rec, _ = precision_recall_curve(y_test, proba)
        axes[1].plot(rec, prec, label=f"{name} (AP={results[name]['pr_auc']:.3f})")
    prec_iso, rec_iso, _ = precision_recall_curve(y_test, iso_scores)
    axes[1].plot(rec_iso, prec_iso, label=f"isolation_forest (AP={results['isolation_forest_unsupervised']['pr_auc']:.3f})", ls="--")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC curves"); axes[0].legend(fontsize=8)
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall curves (the metric that matters here)"); axes[1].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "04_roc_pr_comparison.png")
    plt.close(fig)

    thresholds = np.arange(0.02, 0.98, 0.02)
    avg_fraud_amount = df[df["Class"] == 1]["Amount"].mean()
    review_cost = 5.0
    econ_rows = []
    test_amounts = X_test["Amount"].values
    for t in thresholds:
        pred_t = (best_proba >= t).astype(int)
        tp_mask = (pred_t == 1) & (y_test.values == 1)
        fp_mask = (pred_t == 1) & (y_test.values == 0)
        fn_mask = (pred_t == 0) & (y_test.values == 1)
        prevented_loss = test_amounts[tp_mask].sum()
        review_costs = fp_mask.sum() * review_cost
        missed_loss = test_amounts[fn_mask].sum()
        net_value = prevented_loss - review_costs - missed_loss
        econ_rows.append({
            "threshold": round(t, 2), "flagged": int(tp_mask.sum() + fp_mask.sum()),
            "true_positives": int(tp_mask.sum()), "false_positives": int(fp_mask.sum()),
            "prevented_loss": round(prevented_loss, 2), "review_costs": round(review_costs, 2),
            "missed_loss": round(missed_loss, 2), "net_value": round(net_value, 2),
        })
    econ_df = pd.DataFrame(econ_rows)
    econ_df.to_csv(ROOT / "reports" / "threshold_economics.csv", index=False)
    best_row = econ_df.loc[econ_df["net_value"].idxmax()]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(econ_df["threshold"], econ_df["net_value"], color="#1B6B6B", lw=2)
    ax.axvline(best_row["threshold"], color="#B0402E", ls="--", label=f"Best threshold = {best_row['threshold']}")
    ax.set_xlabel("Classification threshold")
    ax.set_ylabel("Net value ($): prevented loss − review costs − missed loss")
    ax.set_title(f"Cost-based threshold optimization ({best_name})")
    ax.legend()
    fig.savefig(FIG_DIR / "05_threshold_economics.png")
    plt.close(fig)

    best_pred = (best_proba >= best_row["threshold"]).astype(int)
    cm = confusion_matrix(y_test, best_pred)
    fig, ax = plt.subplots(figsize=(5, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="BuGn", ax=ax, xticklabels=["Legit", "Fraud"], yticklabels=["Legit", "Fraud"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix: {best_name} @ threshold {best_row['threshold']}")
    fig.savefig(FIG_DIR / "06_confusion_matrix.png")
    plt.close(fig)

    if hasattr(fitted[best_name], "feature_importances_"):
        importances = pd.Series(fitted[best_name].feature_importances_, index=FEATURES).sort_values(ascending=False).head(15)
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.barh(importances.index[::-1], importances.values[::-1], color="#1B6B6B")
        ax.set_xlabel("Feature importance")
        ax.set_title(f"Top 15 features: {best_name}")
        fig.savefig(FIG_DIR / "07_feature_importance.png")
        plt.close(fig)

    predictions_out = X_test[["Amount", "hour_of_day"]].copy()
    predictions_out["actual_class"] = y_test.values
    predictions_out["fraud_probability"] = best_proba
    predictions_out.to_csv(ROOT / "reports" / "test_predictions.csv", index=False)

    metrics_out = {
        "eda": insights,
        "model_comparison": results,
        "best_supervised_model": best_name,
        "best_threshold": float(best_row["threshold"]),
        "best_threshold_net_value": float(best_row["net_value"]),
        "default_threshold_0.5_net_value": float(econ_df.iloc[(econ_df["threshold"] - 0.5).abs().idxmin()]["net_value"]),
        "n_test": len(y_test),
        "assumptions": {"review_cost_per_flag": review_cost, "avg_fraud_amount_used_for_loss": round(avg_fraud_amount, 2)},
    }
    METRICS_PATH.write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")
    print(f"\nSaved metrics -> {METRICS_PATH}")
    print(f"Best threshold {best_row['threshold']}: net value ${best_row['net_value']:,.0f} on {len(y_test)} test transactions")


if __name__ == "__main__":
    main()
