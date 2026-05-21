# 04_dashboard.py
# TCS Fee Default Prediction — Interactive Streamlit Dashboard
# Using standard Streamlit components

import os
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from sklearn.metrics import roc_curve
from sqlalchemy import create_engine

load_dotenv()

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="TCS Fee Default Dashboard", page_icon="🏫", layout="wide"
)

# ── Database connection ──────────────────────────────────────
DB_URL = (
    f"postgresql://{os.getenv('POSTGRES_USER')}:"
    f"{os.getenv('POSTGRES_PASSWORD')}@"
    f"{os.getenv('POSTGRES_HOST', 'localhost')}:"
    f"{os.getenv('POSTGRES_PORT', '5432')}/"
    f"{os.getenv('POSTGRES_DB')}"
)


@st.cache_data
def load_data():
    engine = create_engine(DB_URL)
    df = pd.read_sql("SELECT * FROM tcs_fee_records", engine)
    return df


@st.cache_data
def load_summary():
    engine = create_engine(DB_URL)
    return pd.read_sql("SELECT * FROM default_summary", engine)


try:
    df = load_data()
    summary = load_summary()
except Exception as e:
    st.error(f"Database connection failed: {e}")
    st.stop()

# ── Sidebar ──────────────────────────────────────────────────
st.sidebar.title("🏫 TCS Analytics")
st.sidebar.markdown("**Treasures Christian School**")
st.sidebar.markdown("Fee Default Prediction System")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    [
        "Overview",
        "Exploratory Analysis",
        "Default Risk Factors",
        "Prediction Model",
        "Student Risk Lookup",
    ],
    format_func=lambda x: "Model Comparison" if x == "Prediction Model" else x,
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Filters**")
years = ["All"] + sorted(df["academic_year"].unique().tolist())
selected_year = st.sidebar.selectbox("Academic Year", years)
terms = ["All"] + sorted(df["term"].unique().tolist())
selected_term = st.sidebar.selectbox("Term", terms)
levels = ["All"] + sorted(df["level"].unique().tolist())
selected_level = st.sidebar.selectbox("Level", levels)

filtered = df.copy()
if selected_year != "All":
    filtered = filtered[filtered["academic_year"] == selected_year]
if selected_term != "All":
    filtered = filtered[filtered["term"] == selected_term]
if selected_level != "All":
    filtered = filtered[filtered["level"] == selected_level]

st.sidebar.markdown(f"**Showing:** {len(filtered):,} of {len(df):,} records")

# ════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW

if page == "Overview":
    st.title("🏫 TCS Fee Default Prediction Dashboard")
    st.markdown(
        "Real-time analytics for student fee payment behaviour at Treasures Christian School, Ho, Ghana."
    )
    st.markdown("---")

    total = len(filtered)
    defaults = int(filtered["defaulted"].sum())
    default_rate = defaults / total * 100
    full_paid = int((filtered["payment_status"] == "Full Paid").sum())
    avg_fee = filtered["fee_amount"].mean()
    avg_paid = filtered["amount_paid"].mean()
    collection_rate = avg_paid / avg_fee * 100

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Records", f"{total:,}")
    col2.metric("Default Rate", f"{default_rate:.1f}%", f"{defaults} defaults")
    col3.metric("Full Paid", f"{full_paid:,}", f"{full_paid / total * 100:.1f}%")
    col4.metric("Avg Fee", f"GHS {avg_fee:,.0f}", f"Avg paid: GHS {avg_paid:,.0f}")
    col5.metric("Collection Rate", f"{collection_rate:.1f}%")

    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Payment Status Breakdown")
        status_counts = filtered["payment_status"].value_counts().reset_index()
        status_counts.columns = ["Status", "Count"]
        fig = px.pie(
            status_counts,
            values="Count",
            names="Status",
            color="Status",
            color_discrete_map={
                "Full Paid": "#2ecc71",
                "Partially Paid": "#f39c12",
                "Unpaid": "#e74c3c",
            },
            hole=0.4,
        )
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Default Rate by Academic Year")
        trend = df.groupby("academic_year")["defaulted"].mean().reset_index()
        trend.columns = ["Year", "Rate"]
        trend["Rate"] = trend["Rate"] * 100
        fig = px.bar(
            trend,
            x="Year",
            y="Rate",
            color="Rate",
            color_continuous_scale=["#2ecc71", "#f39c12", "#e74c3c"],
            text=trend["Rate"].round(1).astype(str) + "%",
            labels={"Rate": "Default Rate (%)"},
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(height=350, showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Summary by Year, Term and Level")
    st.dataframe(summary, use_container_width=True, height=300)


# ════════════════════════════════════════════════════════════
# PAGE 2 — EXPLORATORY ANALYSIS

elif page == "Exploratory Analysis":
    st.title("📊 Exploratory Data Analysis")
    st.markdown("Distribution and relationship analysis across all features.")
    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(["Distributions", "Boxplots", "Correlations"])

    with tab1:
        st.subheader("Numeric Feature Distributions")
        num_col = st.selectbox(
            "Select feature",
            [
                "fee_amount",
                "discounted_fee",
                "amount_paid",
                "first_payment_amount",
                "total_payments_made",
                "days_to_first_payment",
            ],
        )
        col1, col2 = st.columns(2)
        with col1:
            fig = px.histogram(
                filtered,
                x=num_col,
                nbins=40,
                color_discrete_sequence=["#3498db"],
                title=f"Distribution of {num_col}",
            )
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = px.histogram(
                filtered,
                x=num_col,
                color="payment_status",
                nbins=40,
                barmode="overlay",
                opacity=0.7,
                color_discrete_map={
                    "Full Paid": "#2ecc71",
                    "Partially Paid": "#f39c12",
                    "Unpaid": "#e74c3c",
                },
                title=f"{num_col} by Payment Status",
            )
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Summary Statistics")
        num_cols = [
            "fee_amount",
            "discounted_fee",
            "amount_paid",
            "first_payment_amount",
            "total_payments_made",
            "days_to_first_payment",
        ]
        st.dataframe(filtered[num_cols].describe().round(2), use_container_width=True)

    with tab2:
        st.subheader("Feature vs Default Status")
        box_col = st.selectbox(
            "Select feature for boxplot",
            [
                "fee_amount",
                "amount_paid",
                "first_payment_amount",
                "total_payments_made",
                "days_to_first_payment",
            ],
        )
        fig = px.box(
            filtered,
            x="payment_status",
            y=box_col,
            color="payment_status",
            color_discrete_map={
                "Full Paid": "#2ecc71",
                "Partially Paid": "#f39c12",
                "Unpaid": "#e74c3c",
            },
            title=f"{box_col} by Payment Status",
            points="outliers",
        )
        fig.update_layout(height=450, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.subheader("Correlation Heatmap")
        num_cols = [
            "fee_amount",
            "discounted_fee",
            "amount_paid",
            "first_payment_amount",
            "total_payments_made",
            "days_to_first_payment",
            "defaulted",
        ]
        corr = filtered[num_cols].dropna().corr().round(2)
        fig = px.imshow(
            corr,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="RdYlGn",
            title="Pearson Correlation Matrix",
            zmin=-1,
            zmax=1,
        )
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)


# ════════════════════════════════════════════════════════════
# PAGE 3 — DEFAULT RISK FACTORS

elif page == "Default Risk Factors":
    st.title("🔍 Default Risk Factor Analysis")
    st.markdown("Which student and payment characteristics drive default risk?")
    st.markdown("---")

    cat_options = {
        "Academic Year": "academic_year",
        "Term": "term",
        "Level": "level",
        "Discount Type": "discount_type",
        "Has UCMAS": "has_ucmas",
        "Is Staff Child": "is_staff_child",
        "Post Restructuring": "post_restructuring",
        "Complied Part Payment Policy": "complied_part_payment_policy",
        "Complied Final Payment Policy": "complied_final_payment_policy",
    }

    selected_cat = st.selectbox("Select category", list(cat_options.keys()))
    col_name = cat_options[selected_cat]

    rate_df = (
        filtered.groupby(col_name)["defaulted"]
        .agg(["mean", "sum", "count"])
        .reset_index()
    )
    rate_df.columns = [col_name, "Default Rate", "Defaults", "Total"]
    rate_df["Default Rate %"] = (rate_df["Default Rate"] * 100).round(2)

    col1, col2 = st.columns([2, 1])
    with col1:
        fig = px.bar(
            rate_df,
            x=col_name,
            y="Default Rate %",
            color="Default Rate %",
            color_continuous_scale=["#2ecc71", "#f39c12", "#e74c3c"],
            title=f"Default Rate by {selected_cat}",
            text="Default Rate %",
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(height=400, showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.markdown("**Breakdown Table**")
        st.dataframe(
            rate_df[[col_name, "Total", "Defaults", "Default Rate %"]].sort_values(
                "Default Rate %", ascending=False
            ),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("---")
    st.subheader("Default Rate Heatmap — Year × Term")
    pivot = (
        df.groupby(["academic_year", "term"])["defaulted"]
        .mean()
        .mul(100)
        .round(2)
        .reset_index()
        .pivot(index="academic_year", columns="term", values="defaulted")
    )
    fig = px.imshow(
        pivot,
        text_auto=True,
        color_continuous_scale=["#2ecc71", "#f39c12", "#e74c3c"],
        title="Default Rate (%) by Academic Year and Term",
        zmin=0,
        zmax=40,
    )
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Fee Amount vs First Payment Amount")
    fig = px.scatter(
        filtered.sample(min(500, len(filtered))),
        x="fee_amount",
        y="first_payment_amount",
        color="payment_status",
        color_discrete_map={
            "Full Paid": "#2ecc71",
            "Partially Paid": "#f39c12",
            "Unpaid": "#e74c3c",
        },
        title="Fee Amount vs First Payment Amount (sample of 500)",
        opacity=0.7,
    )
    fig.update_layout(height=420)
    st.plotly_chart(fig, use_container_width=True)


# ════════════════════════════════════════════════════════════
# PAGE 4 — MODEL COMPARISON

elif page == "Prediction Model":
    st.title("🤖 Model Comparison & Evaluation")
    st.markdown(
        "Four classifiers trained on the same 80/20 stratified split and evaluated "
        "on the held-out 20% test set (n = 456). 5-fold stratified cross-validation "
        "is reported to check for overfitting."
    )
    st.markdown("---")

    with st.spinner("Training all models on PostgreSQL data…"):
        sys.path.insert(0, "/app/src")
        sys.path.insert(0, "src")
        from model import get_comparison_artifacts

        arts = get_comparison_artifacts()

    comparison_df = arts["comparison_df"]
    cv_df = arts["cv_df"]
    roc_data = arts["roc_data"]
    lr = arts["lr_extras"]
    y_test_all = arts["y_test"]

    # ── Model comparison table ────────────────────────────────
    st.subheader("Test-Set Performance — All Models")
    st.dataframe(
        comparison_df.style.highlight_max(
            subset=["Accuracy", "ROC-AUC", "Precision (Default)", "Recall (Default)", "F1 (Default)"],
            color="#d4edda",
            axis=0,
        ).format("{:.4f}"),
        use_container_width=True,
    )

    st.markdown("---")

    # ── ROC curves overlay ────────────────────────────────────
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("ROC Curves — All Models")
        MODEL_COLOURS = {
            "Logistic Regression": "#e74c3c",
            "Decision Tree": "#f39c12",
            "Random Forest": "#2ecc71",
            "Gradient Boosting": "#3498db",
        }
        fig = go.Figure()
        for name, rd in roc_data.items():
            fig.add_trace(go.Scatter(
                x=rd["fpr"], y=rd["tpr"],
                mode="lines",
                name=f"{name} (AUC={rd['auc']:.3f})",
                line=dict(color=MODEL_COLOURS[name], width=2.2),
            ))
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode="lines",
            name="Random (AUC=0.500)",
            line=dict(color="grey", width=1.2, dash="dash"),
        ))
        fig.update_layout(
            height=420,
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            legend=dict(x=0.55, y=0.1),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("5-Fold Cross-Validation Results")
        st.markdown("Mean ± std over 5 stratified folds (full dataset). "
                    "Small std relative to mean indicates no overfitting.")
        st.dataframe(cv_df, use_container_width=True)

        st.markdown("---")
        st.subheader("Recall vs Precision — Default Class")
        bar_df = comparison_df[["Recall (Default)", "Precision (Default)"]].reset_index()
        bar_df_m = bar_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
        fig2 = px.bar(
            bar_df_m, x="Model", y="Score", color="Metric", barmode="group",
            color_discrete_map={"Recall (Default)": "#e74c3c", "Precision (Default)": "#3498db"},
            text_auto=".2f",
        )
        fig2.update_layout(height=320, yaxis_range=[0, 1])
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")

    # ── LR deep-dive ─────────────────────────────────────────
    st.subheader("Logistic Regression — Detailed View")
    tab1, tab2, tab3 = st.tabs(["Confusion Matrix", "Coefficients", "Probability Distribution"])

    with tab1:
        cm = lr["cm"]
        cm_df = pd.DataFrame(
            cm,
            index=["Actually Paid", "Actually Defaulted"],
            columns=["Predicted Paid", "Predicted Defaulted"],
        )
        fig = px.imshow(
            cm_df,
            text_auto=True,
            color_continuous_scale=["white", "#2E4057"],
            title="Confusion Matrix (Test Set, n=456)",
        )
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        coef_df = lr["coef_df"].copy()
        coef_df["Color"] = coef_df["Coefficient"].apply(
            lambda x: "#2ecc71" if x < 0 else "#e74c3c"
        )
        fig = go.Figure(go.Bar(
            x=coef_df["Coefficient"],
            y=coef_df["Feature"],
            orientation="h",
            marker_color=coef_df["Color"],
            text=coef_df["Coefficient"].round(3),
            textposition="outside",
        ))
        fig.update_layout(
            height=500,
            xaxis_title="Coefficient Value",
            title="LR Coefficients (Green = Protective, Red = Risk Factor)",
            margin=dict(l=220),
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        prob_df = pd.DataFrame({
            "Probability": lr["y_prob"],
            "Actual": y_test_all.map({0: "Full Paid", 1: "Defaulted"}).values,
        })
        fig = px.histogram(
            prob_df, x="Probability", color="Actual",
            nbins=50, barmode="overlay", opacity=0.7,
            color_discrete_map={"Full Paid": "#2ecc71", "Defaulted": "#e74c3c"},
            title="Predicted Default Probability by Actual Class",
        )
        fig.add_vline(x=0.5, line_dash="dash", line_color="black",
                      annotation_text="Threshold (0.5)")
        fig.update_layout(height=380)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ── Tree model feature importance ─────────────────────────
    if "feature_importance" in lr:
        st.subheader("Feature Importance — Tree Models")
        fi_tabs = st.tabs(list(lr["feature_importance"].keys()))
        for tab, (model_name, fi_df) in zip(fi_tabs, lr["feature_importance"].items()):
            with tab:
                fig = go.Figure(go.Bar(
                    x=fi_df["Importance"],
                    y=fi_df["Feature"],
                    orientation="h",
                    marker_color="#3498db",
                    text=fi_df["Importance"].round(4),
                    textposition="outside",
                ))
                fig.update_layout(
                    height=480,
                    xaxis_title="Feature Importance (Gini)",
                    title=f"{model_name} — Feature Importance",
                    margin=dict(l=220),
                )
                st.plotly_chart(fig, use_container_width=True)


# ════════════════════════════════════════════════════════════
# PAGE 5 — STUDENT RISK LOOKUP

elif page == "Student Risk Lookup":
    st.title("🎯 Student Risk Lookup")
    st.markdown("Search for any student to see their payment history across all terms.")
    st.markdown("---")

    search = st.text_input("Search by Student ID or Name", placeholder="e.g. STU_0001")

    if search:
        mask = df["student_id"].str.contains(search, case=False, na=False) | df[
            "full_name"
        ].str.contains(search, case=False, na=False)
        results = df[mask]

        if len(results) == 0:
            st.warning("No student found matching that search.")
        else:
            student_ids = results["student_id"].unique()
            if len(student_ids) > 1:
                selected_id = st.selectbox(
                    f"Found {len(student_ids)} students — select one:", student_ids
                )
                student_df = results[results["student_id"] == selected_id]
            else:
                student_df = results

            name = student_df["full_name"].iloc[0]
            sid = student_df["student_id"].iloc[0]
            total_terms = len(student_df)
            total_defaults = int(student_df["defaulted"].sum())
            default_rate = total_defaults / total_terms * 100

            st.subheader(f"{name} ({sid})")

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Terms on Record", total_terms)
            col2.metric("Total Defaults", total_defaults)
            col3.metric("Personal Default Rate", f"{default_rate:.1f}%")
            col4.metric("Level", student_df["level"].iloc[0])

            st.markdown("---")
            st.markdown("**Payment History**")
            history = student_df[
                [
                    "academic_year",
                    "term",
                    "fee_amount",
                    "amount_paid",
                    "payment_status",
                    "days_to_first_payment",
                    "total_payments_made",
                ]
            ].sort_values(["academic_year", "term"])
            st.dataframe(history, use_container_width=True, hide_index=True)

            st.markdown("**Payment Timeline**")
            fig = px.bar(
                student_df,
                x=student_df["academic_year"] + " " + student_df["term"],
                y="amount_paid",
                color="payment_status",
                color_discrete_map={
                    "Full Paid": "#2ecc71",
                    "Partially Paid": "#f39c12",
                    "Unpaid": "#e74c3c",
                },
                title="Amount Paid per Term",
                labels={"x": "Term", "amount_paid": "Amount Paid (GHS)"},
            )
            fig.update_layout(height=380, showlegend=True)
            st.plotly_chart(fig, use_container_width=True)

    else:
        st.subheader("High Risk Students")
        st.markdown("Students with 2 or more defaults across all terms:")
        risk = (
            df.groupby(["student_id", "full_name"])
            .agg(
                terms=("defaulted", "count"),
                defaults=("defaulted", "sum"),
                avg_paid=("amount_paid", "mean"),
                last_year=("academic_year", "max"),
            )
            .reset_index()
        )
        risk["default_rate"] = (risk["defaults"] / risk["terms"] * 100).round(1)
        high_risk = risk[risk["defaults"] >= 2].sort_values("defaults", ascending=False)
        high_risk.columns = [
            "Student ID",
            "Name",
            "Terms",
            "Defaults",
            "Avg Paid (GHS)",
            "Last Year",
            "Default Rate %",
        ]
        st.dataframe(
            high_risk.reset_index(drop=True), use_container_width=True, hide_index=True
        )
