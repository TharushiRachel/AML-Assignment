import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from expense_analyzer import (
    load_expenses,
    prepare_weekly_data,
    predict_next_week_expenses,
)


sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)


def compute_basic_stats(df: pd.DataFrame) -> dict:
    return {
        "Total transactions": len(df),
        "Date range": f"{df['Date'].min().date()} to {df['Date'].max().date()}",
        "Total expenses (Rs)": f"{df['Amount(Rs)'].sum():,.2f}",
        "Average per transaction (Rs)": f"{df['Amount(Rs)'].mean():,.2f}",
        "Median expense (Rs)": f"{df['Amount(Rs)'].median():,.2f}",
        "Min expense (Rs)": f"{df['Amount(Rs)'].min():,.2f}",
        "Max expense (Rs)": f"{df['Amount(Rs)'].max():,.2f}",
        "Std dev (Rs)": f"{df['Amount(Rs)'].std():,.2f}",
    }


def compute_category_stats(df: pd.DataFrame) -> pd.DataFrame:
    stats = (
        df.groupby("Category")
        .agg({"Amount(Rs)": ["sum", "mean", "count"]})
        .round(2)
    )
    stats.columns = ["Total (Rs)", "Average (Rs)", "Count"]
    return stats.sort_values("Total (Rs)", ascending=False)


def compute_monthly_stats(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Year-Month"] = df["Date"].dt.to_period("M")
    stats = (
        df.groupby("Year-Month")
        .agg({"Amount(Rs)": ["sum", "mean", "count"]})
        .round(2)
    )
    stats.columns = ["Total (Rs)", "Average (Rs)", "Count"]
    return stats


def plot_category_expenses(category_stats: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    category_stats["Total (Rs)"].plot(kind="bar", ax=axes[0], color="steelblue")
    axes[0].set_title("Total Expenses by Category")
    axes[0].set_xlabel("Category")
    axes[0].set_ylabel("Amount (Rs)")
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].grid(axis="y", alpha=0.3)

    category_stats["Total (Rs)"].plot(
        kind="pie", ax=axes[1], autopct="%1.1f%%", startangle=90
    )
    axes[1].set_title("Percentage of Expenses by Category")
    axes[1].set_ylabel("")

    plt.tight_layout()
    return fig


def plot_monthly_trends(monthly_stats: pd.DataFrame):
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    monthly_stats["Total (Rs)"].plot(
        kind="line", marker="o", ax=axes[0], color="darkgreen", linewidth=2, markersize=8
    )
    axes[0].set_title("Monthly Total Expenses Trend")
    axes[0].set_xlabel("Month")
    axes[0].set_ylabel("Amount (Rs)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].tick_params(axis="x", rotation=45)

    monthly_stats["Average (Rs)"].plot(kind="bar", ax=axes[1], color="coral")
    axes[1].set_title("Monthly Average Expense per Transaction")
    axes[1].set_xlabel("Month")
    axes[1].set_ylabel("Amount (Rs)")
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    return fig


def plot_predictions(prediction_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    prediction_df_sorted = prediction_df.sort_values(
        "Predicted Amount (Rs)", ascending=True
    )
    axes[0].barh(
        prediction_df_sorted["Category"],
        prediction_df_sorted["Predicted Amount (Rs)"],
        color="steelblue",
    )
    axes[0].set_title("Predicted Expenses for Next Week by Category")
    axes[0].set_xlabel("Predicted Amount (Rs)")
    axes[0].set_ylabel("Category")
    axes[0].grid(axis="x", alpha=0.3)

    for i, v in enumerate(prediction_df_sorted["Predicted Amount (Rs)"]):
        axes[0].text(
            v + max(prediction_df_sorted["Predicted Amount (Rs)"]) * 0.01,
            i,
            f"Rs. {v:,.0f}",
            va="center",
            fontsize=9,
        )

    axes[1].pie(
        prediction_df["Predicted Amount (Rs)"],
        labels=prediction_df["Category"],
        autopct="%1.1f%%",
        startangle=90,
    )
    axes[1].set_title("Predicted Expense Distribution")

    plt.tight_layout()
    return fig


def main():
    st.set_page_config(page_title="Expense Analyzer", layout="wide")
    st.title("Expense Analyzer - Predictions Dashboard")
    st.write(
        "Upload your `expenses.csv` to view summaries, trends, and next-week predictions."
    )

    uploaded_file = st.file_uploader("Upload expenses.csv", type=["csv"])

    if uploaded_file is None:
        st.info("Please upload your CSV file to begin.")
        return

    try:
        df = load_expenses(uploaded_file)
    except Exception as exc:
        st.error(f"Failed to load file: {exc}")
        return

    if df.empty:
        st.warning("No valid rows found after preprocessing.")
        return

    st.success(f"Loaded {len(df)} expense records.")

    st.subheader("Data Preview")
    st.dataframe(df.head(10))

    st.subheader("Basic Statistics")
    stats = compute_basic_stats(df)
    cols = st.columns(4)
    for idx, (label, value) in enumerate(stats.items()):
        cols[idx % 4].metric(label, value)

    st.subheader("Category Analysis")
    category_stats = compute_category_stats(df)
    st.dataframe(category_stats)
    st.pyplot(plot_category_expenses(category_stats))

    st.subheader("Monthly Analysis")
    monthly_stats = compute_monthly_stats(df)
    st.dataframe(monthly_stats)
    st.pyplot(plot_monthly_trends(monthly_stats))

    st.subheader("Top Expenses")
    top_n = st.slider("Number of top expenses", min_value=5, max_value=25, value=10)
    top = df.nlargest(top_n, "Amount(Rs)")[
        ["Date", "Category", "Amount(Rs)", "Description"]
    ].copy()
    top["Date"] = top["Date"].dt.date
    st.dataframe(top, use_container_width=True)

    st.subheader("Next Week Predictions")
    prediction_df, next_week_start = predict_next_week_expenses(df)
    st.write(
        f"Prediction week starting: {next_week_start.strftime('%Y-%m-%d')}"
    )
    st.dataframe(prediction_df, use_container_width=True)
    st.pyplot(plot_predictions(prediction_df))

    st.subheader("Weekly Data (Model Input)")
    weekly_data = prepare_weekly_data(df)
    st.dataframe(weekly_data.tail(12), use_container_width=True)


if __name__ == "__main__":
    main()
