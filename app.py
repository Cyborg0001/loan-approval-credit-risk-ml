"""Automated Loan Approval & Credit Risk Analysis System (Streamlit Dashboard)."""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import streamlit as st
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.tree import plot_tree

DATA_DIR = Path(__file__).resolve().parent / "data"
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"

st.set_page_config(
    page_title="Automated Loan Approval & Credit Risk System",
    page_icon="🏦",
    layout="wide",
)


@st.cache_data
def load_metadata() -> dict:
    with open(ARTIFACTS_DIR / "metadata.json", "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_metrics() -> pd.DataFrame:
    return pd.read_csv(ARTIFACTS_DIR / "model_comparison_metrics.csv")


@st.cache_data
def load_dataset() -> pd.DataFrame:
    data_csv = DATA_DIR / "loan_approval_dataset.csv"
    if data_csv.exists():
        return pd.read_csv(data_csv)
    return pd.read_csv(ARTIFACTS_DIR / "loan_approval_dataset.csv")


@st.cache_data
def load_eda_summary() -> dict:
    return joblib.load(ARTIFACTS_DIR / "eda_summary.joblib")


@st.cache_data
def load_test_data() -> dict:
    return joblib.load(ARTIFACTS_DIR / "test_data.joblib")


@st.cache_data
def load_lab_report_pdf():
    report_path = Path(__file__).resolve().parent / "LAB_REPORT.pdf"
    if report_path.exists():
        return report_path.read_bytes()
    return None


@st.cache_resource
def load_all_pipelines(model_files: dict) -> dict:
    pipelines = {}
    for model_name, filename in model_files.items():
        pipelines[model_name] = joblib.load(ARTIFACTS_DIR / filename)
    return pipelines


metadata = load_metadata()
metrics_df = load_metrics()
df_raw = load_dataset()
eda_summary = load_eda_summary()
test_data = load_test_data()
pipelines = load_all_pipelines(metadata["model_files"])

X_test = test_data["X_test"]
y_test = test_data["y_test"]
model_names = list(pipelines.keys())
best_roc_model = metadata["best_by_roc_auc"]
best_acc_model = metadata["best_by_accuracy"]
best_prec_model = metadata["best_by_precision"]

# Sidebar context
with st.sidebar:
    st.header("System Overview")
    st.markdown(
        "**Course:** CSE 404 Machine Learning Lab  \n"
        "**Domain:** Loan Approval & Credit Risk"
    )
    st.divider()
    st.metric("Dataset Samples", f"{metadata['dataset_shape'][0]}")
    st.metric(
        "Train / Test Split",
        f"{metadata['train_size']} / {metadata['test_size']} (80/20)",
    )
    st.metric("Top Model (ROC-AUC)", best_roc_model)
    st.divider()
    report_pdf_bytes = load_lab_report_pdf()
    if report_pdf_bytes is not None:
        st.download_button(
            label="Download Lab Report (PDF)",
            data=report_pdf_bytes,
            file_name="CSE404_Loan_Approval_Lab_Report.pdf",
            mime="application/pdf",
        )
    st.markdown(
        "[GitHub Repository](https://github.com/Cyborg0001/loan-approval-credit-risk-ml) · "
        "[Dataset](https://github.com/Cyborg0001/loan-approval-credit-risk-ml/tree/main/data) · "
        "[Project Page](https://cyborg0001.github.io/loan-approval-credit-risk-ml/)"
    )
    st.divider()
    st.caption(
        f"Runtime `scikit-learn`: `{sklearn.__version__}`  \n"
        f"Serialized `scikit-learn`: `{metadata['versions']['scikit_learn']}`"
    )

st.title("Automated Loan Approval and Credit Risk Analysis System")
st.caption(
    "End-to-end credit risk evaluation comparing 7 scikit-learn pipelines (Classical Classifiers + Bagging, Boosting & Stacking Ensembles)."
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Live Loan Predictor",
        "2. Dataset & EDA",
        "3. Model Comparison",
        "4. Visual Explainability",
    ]
)

# ---------------------------------------------------------------------------
# Tab 1: Live Loan Predictor
# ---------------------------------------------------------------------------
with tab1:
    st.subheader("Real-Time Applicant Credit Risk Assessment")

    # Initialize defaults once in session_state before rendering widgets
    defaults = {
        "inp_age": 42,
        "inp_income": 105000,
        "inp_credit_score": 810,
        "inp_employment": "Government",
        "inp_existing_loan": "No",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    def apply_preset(age: int, income: int, credit_score: int, employment: str, existing_loan: str) -> None:
        st.session_state["inp_age"] = age
        st.session_state["inp_income"] = income
        st.session_state["inp_credit_score"] = credit_score
        st.session_state["inp_employment"] = employment
        st.session_state["inp_existing_loan"] = existing_loan

    st.markdown("**Quick-Fill Applicant Presets:**")
    pcol1, pcol2, pcol3, _ = st.columns([1.2, 1.2, 1.2, 2.4])
    with pcol1:
        st.button(
            "Low-Risk Applicant",
            on_click=apply_preset,
            args=(42, 105000, 810, "Government", "No"),
        )
    with pcol2:
        st.button(
            "Borderline Applicant",
            on_click=apply_preset,
            args=(34, 62000, 585, "Private", "No"),
        )
    with pcol3:
        st.button(
            "High-Risk Applicant",
            on_click=apply_preset,
            args=(22, 24000, 360, "Unemployed", "Yes"),
        )

    left_col, right_col = st.columns([1.15, 1.0], gap="large")

    employment_options = eda_summary["categorical_options"]["employment_type"]
    loan_options = eda_summary["categorical_options"]["existing_loan"]

    with left_col:
        st.markdown("#### Applicant Profile & Controls")
        c1, c2 = st.columns(2)
        with c1:
            age = st.number_input("Age (years)", min_value=18, max_value=75, step=1, key="inp_age")
            credit_score = st.slider(
                "Credit Score",
                min_value=300,
                max_value=850,
                step=1,
                key="inp_credit_score",
            )
            employment_type = st.selectbox(
                "Employment Type",
                options=employment_options,
                key="inp_employment",
            )
        with c2:
            income = st.number_input(
                "Annual Income ($)",
                min_value=10000,
                max_value=250000,
                step=1000,
                key="inp_income",
            )
            existing_loan = st.selectbox(
                "Existing Loan",
                options=loan_options,
                key="inp_existing_loan",
            )

        selected_model_tab1 = st.selectbox(
            "Select Classification Pipeline",
            options=model_names,
            index=model_names.index(best_roc_model),
            key="tab1_model_selector",
        )
        threshold = st.slider(
            "Decision Threshold (Approval Cutoff)",
            min_value=0.00,
            max_value=1.00,
            value=0.50,
            step=0.01,
            help="Higher threshold reduces False Positives (risky approvals) by requiring higher model confidence.",
        )

    input_df = pd.DataFrame(
        [
            {
                "age": int(age),
                "income": float(income),
                "credit_score": float(credit_score),
                "employment_type": employment_type,
                "existing_loan": existing_loan,
            }
        ]
    )

    active_pipeline = pipelines[selected_model_tab1]
    probs = active_pipeline.predict_proba(input_df)[0]
    prob_reject = float(probs[0])
    prob_approve = float(probs[1])
    decision_approved = prob_approve >= threshold

    with right_col:
        st.markdown("#### Prediction Output")
        if decision_approved:
            st.success(
                f"### APPROVED  \n"
                f"**{selected_model_tab1}** estimates **{prob_approve * 100:.2f}%** approval probability "
                f"(>= `{threshold:.2f}` threshold)."
            )
        else:
            st.error(
                f"### NOT APPROVED  \n"
                f"**{selected_model_tab1}** estimates **{prob_approve * 100:.2f}%** approval probability "
                f"(< `{threshold:.2f}` threshold)."
            )

        m1, m2, m3 = st.columns(3)
        m1.metric("Approval Probability", f"{prob_approve * 100:.2f}%")
        m2.metric("Rejection Probability", f"{prob_reject * 100:.2f}%")
        m3.metric("Active Threshold", f"{threshold * 100:.0f}%")

        # Probability vs threshold bar
        fig_bar, ax_bar = plt.subplots(figsize=(6.5, 1.9))
        bar_color = "#2ca02c" if decision_approved else "#d9534f"
        ax_bar.barh(["P(Approved)"], [prob_approve], color=bar_color, height=0.45, edgecolor="#222222")
        ax_bar.axvline(threshold, color="#1f2937", linestyle="--", linewidth=2.0, label=f"Threshold ({threshold:.2f})")
        ax_bar.set_xlim(0.0, 1.0)
        ax_bar.set_xlabel("Probability")
        ax_bar.legend(loc="upper right", frameon=True)
        ax_bar.grid(axis="x", linestyle="--", alpha=0.4)
        plt.tight_layout()
        st.pyplot(fig_bar)
        plt.close(fig_bar)

    with st.expander("Compare All 7 Models on This Applicant Profile", expanded=True):
        all_preds = []
        for name, pipe in pipelines.items():
            p = float(pipe.predict_proba(input_df)[0][1])
            all_preds.append(
                {
                    "Model": name,
                    "Approval Probability": round(p, 4),
                    "Approval %": f"{p * 100:.2f}%",
                    "Decision @ Threshold": "Approved" if p >= threshold else "Not Approved",
                }
            )
        st.dataframe(pd.DataFrame(all_preds), hide_index=True)


# ---------------------------------------------------------------------------
# Tab 2: Dataset & EDA
# ---------------------------------------------------------------------------
with tab2:
    st.subheader("Dataset Overview & Exploratory Data Analysis")

    class_dist = eda_summary["class_distribution"]
    total_rows = eda_summary["shape"][0]
    total_cols = eda_summary["shape"][1]
    total_missing = sum(eda_summary["missing_values"].values())
    approval_rate = 100.0 * class_dist.get(1, 0) / total_rows

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Applicants", f"{total_rows}")
    k2.metric("Columns (Features + Target)", f"{total_cols} (5 + 1)")
    k3.metric("Missing Values", f"{total_missing}")
    k4.metric("Overall Approval Rate", f"{approval_rate:.1f}%")

    view_full = st.toggle("Show full dataset (120 rows) instead of first 5 rows", value=False)
    if view_full:
        st.markdown("#### Full Loan Approval Dataset")
        st.dataframe(df_raw)
    else:
        st.markdown("#### First 5 Rows (`df.head()`)")
        st.dataframe(eda_summary["head"])

    c_left, c_right = st.columns(2, gap="large")
    with c_left:
        st.markdown("#### Schema & Missing-Value Summary")
        schema_df = pd.DataFrame(
            {
                "Column": eda_summary["columns"],
                "Data Type": [eda_summary["dtypes"][c] for c in eda_summary["columns"]],
                "Missing Count": [eda_summary["missing_values"][c] for c in eda_summary["columns"]],
            }
        )
        st.dataframe(schema_df, hide_index=True)

    with c_right:
        st.markdown("#### Descriptive Statistics (`df.describe()`)")
        st.dataframe(eda_summary["describe"].round(2))

    st.divider()
    plot_c1, plot_c2 = st.columns(2, gap="large")
    with plot_c1:
        st.markdown("#### Target Class Distribution (`loan_approved`)")
        fig_cls, ax_cls = plt.subplots(figsize=(6.2, 4.3))
        labels = ["Not Approved (0)", "Approved (1)"]
        counts = [class_dist.get(0, 0), class_dist.get(1, 0)]
        bars = ax_cls.bar(labels, counts, color=["#d9534f", "#2ca02c"], width=0.52, edgecolor="#222222")
        for bar, cnt in zip(bars, counts):
            ax_cls.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.0,
                f"{cnt} ({100 * cnt / total_rows:.1f}%)",
                ha="center",
                va="bottom",
                fontweight="bold",
            )
        ax_cls.set_ylabel("Applicant Count")
        ax_cls.set_ylim(0, max(counts) * 1.18)
        ax_cls.grid(axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig_cls)
        plt.close(fig_cls)

    with plot_c2:
        st.markdown("#### Feature Distribution by Loan Approval")
        eda_feat = st.selectbox(
            "Select feature to inspect",
            options=["credit_score", "income", "age", "employment_type", "existing_loan"],
            key="eda_feat_select",
        )
        fig_feat, ax_feat = plt.subplots(figsize=(6.2, 4.3))
        if eda_feat in ["credit_score", "income", "age"]:
            sns.boxplot(
                data=df_raw,
                x="loan_approved",
                y=eda_feat,
                hue="loan_approved",
                palette={0: "#d9534f", 1: "#2ca02c"},
                legend=False,
                ax=ax_feat,
            )
            ax_feat.set_xticks([0, 1])
            ax_feat.set_xticklabels(["Not Approved (0)", "Approved (1)"])
            ax_feat.set_xlabel("Loan Approval")
            ax_feat.set_ylabel(eda_feat)
        else:
            sns.countplot(
                data=df_raw,
                x=eda_feat,
                hue="loan_approved",
                palette={0: "#d9534f", 1: "#2ca02c"},
                ax=ax_feat,
            )
            ax_feat.legend(title="loan_approved", labels=["Not Approved (0)", "Approved (1)"])
            plt.xticks(rotation=15)
        ax_feat.grid(axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig_feat)
        plt.close(fig_feat)


# ---------------------------------------------------------------------------
# Tab 3: Model Comparison
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("Benchmarking All 7 Models on Held-Out Test Set (n = 24)")

    all_metric_cols = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    fcol1, fcol2, fcol3 = st.columns([2.0, 2.0, 1.2])
    with fcol1:
        selected_models = st.multiselect(
            "Filter Models",
            options=model_names,
            default=model_names,
        )
    with fcol2:
        selected_metrics = st.multiselect(
            "Filter Metrics",
            options=all_metric_cols,
            default=all_metric_cols,
        )
    with fcol3:
        sort_metric = st.selectbox(
            "Sort By",
            options=all_metric_cols,
            index=all_metric_cols.index("ROC-AUC"),
        )

    if not selected_models or not selected_metrics:
        st.warning("Select at least one model and one metric to display the comparison.")
    else:
        filtered_df = (
            metrics_df[metrics_df["Model"].isin(selected_models)]
            .sort_values(by=sort_metric, ascending=False)
            .reset_index(drop=True)
        )
        display_cols = ["Model"] + selected_metrics
        st.markdown("#### Evaluation Metrics Table")
        styled = filtered_df[display_cols].style.format({m: "{:.4f}" for m in selected_metrics}).highlight_max(
            subset=selected_metrics, color="#d4edda"
        )
        st.dataframe(styled, hide_index=True)

        st.markdown("#### Grouped Performance Comparison Chart")
        fig_cmp, ax_cmp = plt.subplots(figsize=(12, 5.2))
        chart_df = filtered_df.set_index("Model")[selected_metrics]
        chart_df.plot(
            kind="bar",
            ax=ax_cmp,
            width=0.76,
            edgecolor="#222222",
            linewidth=0.5,
        )
        ax_cmp.set_title("Model Performance Comparison", fontsize=13, fontweight="bold")
        ax_cmp.set_ylabel("Score")
        ax_cmp.set_xlabel("")
        ax_cmp.set_ylim(0.0, 1.12)
        ax_cmp.legend(title="Metric", bbox_to_anchor=(1.01, 1), loc="upper left", frameon=True)
        plt.xticks(rotation=20, ha="right")
        ax_cmp.grid(axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig_cmp)
        plt.close(fig_cmp)


# ---------------------------------------------------------------------------
# Tab 4: Visual Explainability
# ---------------------------------------------------------------------------
with tab4:
    st.subheader("Visual Explainability, Diagnostics & Observations")

    selected_model_tab4 = st.selectbox(
        "Inspect Model Diagnostics (Confusion Matrix & Highlighted ROC Curve)",
        options=model_names,
        index=model_names.index(best_roc_model),
        key="tab4_model_selector",
    )

    diag_c1, diag_c2 = st.columns([1.0, 1.25], gap="large")

    sel_pipe = pipelines[selected_model_tab4]
    y_pred_sel = sel_pipe.predict(X_test)
    cm_sel = confusion_matrix(y_test, y_pred_sel)

    with diag_c1:
        st.markdown(f"#### Confusion Matrix: {selected_model_tab4}")
        fig_cm, ax_cm = plt.subplots(figsize=(5.2, 4.2))
        sns.heatmap(
            cm_sel,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Not Approved", "Approved"],
            yticklabels=["Not Approved", "Approved"],
            annot_kws={"size": 14, "weight": "bold"},
            ax=ax_cm,
        )
        ax_cm.set_xlabel("Predicted Label")
        ax_cm.set_ylabel("Actual Label")
        ax_cm.set_title(f"{selected_model_tab4} (Test Set n={len(y_test)})")
        plt.tight_layout()
        st.pyplot(fig_cm)
        plt.close(fig_cm)

        report_dict = classification_report(
            y_test,
            y_pred_sel,
            target_names=["Not Approved (0)", "Approved (1)"],
            output_dict=True,
            zero_division=0,
        )
        report_df = pd.DataFrame(report_dict).T.round(4)
        with st.expander("View Classification Report"):
            st.dataframe(report_df)

    with diag_c2:
        st.markdown("#### Combined ROC Curves (All 7 Models)")
        fig_roc, ax_roc = plt.subplots(figsize=(7.0, 4.8))
        palette = sns.color_palette("tab10", n_colors=len(model_names))
        for color, m_name in zip(palette, model_names):
            pipe = pipelines[m_name]
            y_prob = pipe.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            auc_val = roc_auc_score(y_test, y_prob)
            is_sel = m_name == selected_model_tab4
            ax_roc.plot(
                fpr,
                tpr,
                color=color,
                linewidth=3.2 if is_sel else 1.6,
                alpha=1.0 if is_sel else 0.72,
                label=f"{m_name} (AUC = {auc_val:.4f})",
            )
        ax_roc.plot([0, 1], [0, 1], linestyle="--", color="#666666", lw=1.4, label="Random (AUC = 0.5000)")
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.set_title("ROC Curve Comparison")
        ax_roc.legend(loc="lower right", fontsize=8.5, frameon=True)
        ax_roc.grid(True, linestyle="--", alpha=0.45)
        plt.tight_layout()
        st.pyplot(fig_roc)
        plt.close(fig_roc)

    st.divider()
    st.markdown("#### Decision Tree Visualization (`max_depth=4`)")
    dt_pipe = pipelines["Decision Tree"]
    raw_names = dt_pipe.named_steps["preprocessor"].get_feature_names_out()
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in raw_names]

    fig_tree, ax_tree = plt.subplots(figsize=(20, 10))
    plot_tree(
        dt_pipe.named_steps["classifier"],
        feature_names=clean_names,
        class_names=["Not Approved", "Approved"],
        filled=True,
        rounded=True,
        fontsize=9,
        ax=ax_tree,
    )
    ax_tree.set_title("Interpretable Loan Approval Rules (Decision Tree)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig_tree)
    plt.close(fig_tree)

    st.divider()
    st.markdown("#### Feature Importance (Tree-Based Ensembles)")
    fi_view = st.radio(
        "Feature Importance View",
        options=["Side-by-Side Comparison", "Random Forest", "Gradient Boosting"],
        horizontal=True,
    )

    rf_imp = pd.Series(
        pipelines["Random Forest"].named_steps["classifier"].feature_importances_,
        index=clean_names,
    ).sort_values(ascending=True)
    gb_imp = pd.Series(
        pipelines["Gradient Boosting"].named_steps["classifier"].feature_importances_,
        index=clean_names,
    ).sort_values(ascending=True)

    if fi_view == "Side-by-Side Comparison":
        fig_fi, axes_fi = plt.subplots(1, 2, figsize=(13.5, 4.8))
        rf_imp.plot(kind="barh", ax=axes_fi[0], color="#1f77b4", edgecolor="#222222")
        axes_fi[0].set_title("Random Forest Feature Importance")
        axes_fi[0].set_xlabel("Importance")
        axes_fi[0].grid(axis="x", linestyle="--", alpha=0.45)

        gb_imp.plot(kind="barh", ax=axes_fi[1], color="#2ca02c", edgecolor="#222222")
        axes_fi[1].set_title("Gradient Boosting Feature Importance")
        axes_fi[1].set_xlabel("Importance")
        axes_fi[1].grid(axis="x", linestyle="--", alpha=0.45)
        plt.tight_layout()
        st.pyplot(fig_fi)
        plt.close(fig_fi)
    elif fi_view == "Random Forest":
        fig_fi, ax_fi = plt.subplots(figsize=(8.5, 4.8))
        rf_imp.plot(kind="barh", ax=ax_fi, color="#1f77b4", edgecolor="#222222")
        ax_fi.set_title("Random Forest Feature Importance")
        ax_fi.set_xlabel("Importance")
        ax_fi.grid(axis="x", linestyle="--", alpha=0.45)
        plt.tight_layout()
        st.pyplot(fig_fi)
        plt.close(fig_fi)
    else:
        fig_fi, ax_fi = plt.subplots(figsize=(8.5, 4.8))
        gb_imp.plot(kind="barh", ax=ax_fi, color="#2ca02c", edgecolor="#222222")
        ax_fi.set_title("Gradient Boosting Feature Importance")
        ax_fi.set_xlabel("Importance")
        ax_fi.grid(axis="x", linestyle="--", alpha=0.45)
        plt.tight_layout()
        st.pyplot(fig_fi)
        plt.close(fig_fi)

    # Grounded summary observation derived strictly from loaded metrics_df
    best_roc_row = metrics_df[metrics_df["Model"] == best_roc_model].iloc[0]
    best_acc_row = metrics_df[metrics_df["Model"] == best_acc_model].iloc[0]
    best_prec_row = metrics_df[metrics_df["Model"] == best_prec_model].iloc[0]
    top_rf_feature = rf_imp.index[-1]
    top_gb_feature = gb_imp.index[-1]

    st.info(
        f"**Analytical Observation:** On the held-out test set (n = {len(y_test)}), "
        f"**{best_roc_model}** achieved the highest ROC-AUC (**{best_roc_row['ROC-AUC']:.4f}**) "
        f"with Accuracy **{best_roc_row['Accuracy']:.4f}** and Precision **{best_roc_row['Precision']:.4f}**. "
        f"**{best_acc_model}** led in overall Accuracy (**{best_acc_row['Accuracy']:.4f}**), while "
        f"**{best_prec_model}** led in Precision (**{best_prec_row['Precision']:.4f}**). "
        f"Tree-based ensembles identify **`{top_rf_feature}`** (Random Forest) and **`{top_gb_feature}`** "
        f"(Gradient Boosting) as primary approval drivers. In credit risk modeling, **Precision** and **ROC-AUC** "
        f"are critical because False Positives represent high-risk applicants erroneously approved for loans, "
        f"leading directly to default losses. Adjusting the decision threshold slider in Tab 1 allows stricter approval cutoffs."
    )
