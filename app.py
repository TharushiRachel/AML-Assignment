import os
import uuid

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from flask import Flask, flash, redirect, render_template, request, url_for

from expense_analyzer import load_expenses, predict_next_week_expenses


matplotlib.use("Agg")
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(BASE_DIR, "static", "plots")

app = Flask(__name__)
app.secret_key = "expense-analyzer"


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


def save_plot(fig, prefix: str) -> str:
    filename = f"{prefix}_{uuid.uuid4().hex}.png"
    path = os.path.join(PLOTS_DIR, filename)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return f"plots/{filename}"


def build_category_plot(category_stats: pd.DataFrame) -> str:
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
    return save_plot(fig, "category")


def build_monthly_plot(monthly_stats: pd.DataFrame) -> str:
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
    return save_plot(fig, "monthly")


def build_prediction_plot(prediction_df: pd.DataFrame) -> str:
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
    return save_plot(fig, "prediction")


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    if "file" not in request.files:
        flash("Please upload a CSV file.")
        return redirect(url_for("index"))

    file = request.files["file"]
    if file.filename == "":
        flash("Please choose a file before submitting.")
        return redirect(url_for("index"))

    try:
        df = load_expenses(file)
    except Exception as exc:
        flash(f"Failed to load file: {exc}")
        return redirect(url_for("index"))

    if df.empty:
        flash("No valid rows found after preprocessing.")
        return redirect(url_for("index"))

    basic_stats = compute_basic_stats(df)
    category_stats = compute_category_stats(df)
    monthly_stats = compute_monthly_stats(df)

    top = df.nlargest(10, "Amount(Rs)")[
        ["Date", "Category", "Amount(Rs)", "Description"]
    ].copy()
    top["Date"] = top["Date"].dt.date

    prediction_df, next_week_start = predict_next_week_expenses(df)

    os.makedirs(PLOTS_DIR, exist_ok=True)
    category_plot = build_category_plot(category_stats)
    monthly_plot = build_monthly_plot(monthly_stats)
    prediction_plot = build_prediction_plot(prediction_df)

    return render_template(
        "index.html",
        basic_stats=basic_stats,
        category_table=category_stats.to_html(classes="data-table"),
        monthly_table=monthly_stats.to_html(classes="data-table"),
        top_table=top.to_html(classes="data-table", index=False),
        prediction_table=prediction_df.to_html(classes="data-table", index=False),
        category_plot=category_plot,
        monthly_plot=monthly_plot,
        prediction_plot=prediction_plot,
        next_week_start=next_week_start.strftime("%Y-%m-%d"),
    )


if __name__ == "__main__":
    app.run(debug=True)
