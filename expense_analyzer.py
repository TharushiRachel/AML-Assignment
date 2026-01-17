import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import numpy as np
from sklearn.linear_model import BayesianRidge
from sklearn.svm import SVR
from sklearn.inspection import PartialDependenceDisplay
import warnings
warnings.filterwarnings('ignore')

# Import SHAP for explainability (with fallback if not available)
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("Warning: SHAP not available. Install with: pip install shap")

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

def _year_week_to_monday_date(year_week: str) -> datetime:
    """
    Convert a label like '2025-W03' into the Monday date of that ISO week.

    This is used to create a continuous weekly time index (a preprocessing step)
    so the ML model sees a consistent timeline even if some weeks have no spends.
    """
    year_str, week_str = year_week.split('-W')
    year = int(year_str)
    week = int(week_str)
    # ISO calendar: Monday=1 ... Sunday=7
    return datetime.fromisocalendar(year, week, 1)

def _monday_date_to_year_week_label(d: datetime) -> str:
    """Convert a date to an ISO 'YYYY-Www' label (e.g., 2025-W03)."""
    iso = d.isocalendar()
    return f"{iso.year}-W{int(iso.week):02d}"

def load_expenses(filename='expenses.csv'):
    """
    Load expense data from CSV file.
    Handles the header row and empty rows at the beginning.
    """
    # -----------------------------
    # PREPROCESSING (CLEANING)
    # -----------------------------
    # Read CSV, skipping empty rows at the beginning (skip first 24 rows, use row 25 as header).
    # We also explicitly select the relevant columns to avoid surprises from extra columns.
    df = pd.read_csv(filename, skiprows=24, header=0, names=['Date', 'Category', 'Amount(Rs)', 'Description'], 
                     usecols=[0, 1, 2, 3])
    
    # Clean up column names (remove any whitespace)
    df.columns = df.columns.str.strip()
    
    # Drop rows that are completely empty (common in exported spreadsheets)
    df = df.dropna(how='all').copy()

    # Convert Date to datetime (invalid parses become NaT, then we drop them)
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df = df.dropna(subset=['Date']).copy()
    
    # Clean Amount column: remove commas and convert to numeric
    # - Encoding/format cleaning: "1,200" -> "1200"
    # - Coerce errors so weird strings become NaN (then we drop those rows)
    df['Amount(Rs)'] = (
        df['Amount(Rs)']
        .astype(str)
        .str.replace(',', '', regex=False)
    )
    df['Amount(Rs)'] = pd.to_numeric(df['Amount(Rs)'], errors='coerce')
    df = df.dropna(subset=['Amount(Rs)']).copy()

    # Optional sanity filtering: expenses should be >= 0 in most datasets.
    # If your CSV includes refunds/adjustments as negatives, comment this line out.
    df = df[df['Amount(Rs)'] >= 0].copy()
    
    # Clean/standardize Category text (basic normalization)
    df['Category'] = df['Category'].astype(str).str.strip().replace({'': 'Unknown'})

    # Fill any missing values in Description (text imputation)
    df['Description'] = df['Description'].fillna('Unknown').astype(str)
    
    # Sort by date
    df = df.sort_values('Date').reset_index(drop=True)
    
    return df

def basic_statistics(df):
    """Display basic statistics about expenses."""
    print("=" * 60)
    print("BASIC STATISTICS")
    print("=" * 60)
    print(f"Total number of transactions: {len(df)}")
    print(f"Date range: {df['Date'].min().date()} to {df['Date'].max().date()}")
    print(f"Total expenses: Rs. {df['Amount(Rs)'].sum():,.2f}")
    print(f"Average expense per transaction: Rs. {df['Amount(Rs)'].mean():,.2f}")
    print(f"Median expense: Rs. {df['Amount(Rs)'].median():,.2f}")
    print(f"Minimum expense: Rs. {df['Amount(Rs)'].min():,.2f}")
    print(f"Maximum expense: Rs. {df['Amount(Rs)'].max():,.2f}")
    print(f"Standard deviation: Rs. {df['Amount(Rs)'].std():,.2f}")
    print()

def category_analysis(df):
    """Analyze expenses by category."""
    print("=" * 60)
    print("CATEGORY ANALYSIS")
    print("=" * 60)
    
    category_stats = df.groupby('Category').agg({
        'Amount(Rs)': ['sum', 'mean', 'count']
    }).round(2)
    category_stats.columns = ['Total (Rs)', 'Average (Rs)', 'Count']
    category_stats = category_stats.sort_values('Total (Rs)', ascending=False)
    
    print(category_stats.to_string())
    print()
    
    return category_stats

def monthly_analysis(df):
    """Analyze expenses by month."""
    print("=" * 60)
    print("MONTHLY ANALYSIS")
    print("=" * 60)
    
    df['Year-Month'] = df['Date'].dt.to_period('M')
    monthly_stats = df.groupby('Year-Month').agg({
        'Amount(Rs)': ['sum', 'mean', 'count']
    }).round(2)
    monthly_stats.columns = ['Total (Rs)', 'Average (Rs)', 'Count']
    
    print(monthly_stats.to_string())
    print()
    
    return monthly_stats

def plot_category_expenses(category_stats):
    """Create visualization of expenses by category."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Total expenses by category
    category_stats['Total (Rs)'].plot(kind='bar', ax=axes[0], color='steelblue')
    axes[0].set_title('Total Expenses by Category', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Category', fontsize=12)
    axes[0].set_ylabel('Amount (Rs)', fontsize=12)
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].grid(axis='y', alpha=0.3)
    
    # Pie chart of expenses by category
    category_stats['Total (Rs)'].plot(kind='pie', ax=axes[1], autopct='%1.1f%%', startangle=90)
    axes[1].set_title('Percentage of Expenses by Category', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('')
    
    plt.tight_layout()
    plt.savefig('category_expenses.png', dpi=300, bbox_inches='tight')
    print("Saved plot: category_expenses.png")
    plt.show()

def plot_monthly_trends(monthly_stats):
    """Create visualization of monthly expense trends."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    # Monthly total expenses
    monthly_stats['Total (Rs)'].plot(kind='line', marker='o', ax=axes[0], color='darkgreen', linewidth=2, markersize=8)
    axes[0].set_title('Monthly Total Expenses Trend', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Month', fontsize=12)
    axes[0].set_ylabel('Amount (Rs)', fontsize=12)
    axes[0].grid(axis='y', alpha=0.3)
    axes[0].tick_params(axis='x', rotation=45)
    
    # Monthly average expenses
    monthly_stats['Average (Rs)'].plot(kind='bar', ax=axes[1], color='coral')
    axes[1].set_title('Monthly Average Expense per Transaction', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Month', fontsize=12)
    axes[1].set_ylabel('Amount (Rs)', fontsize=12)
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('monthly_trends.png', dpi=300, bbox_inches='tight')
    print("Saved plot: monthly_trends.png")
    plt.show()

def top_expenses(df, n=10):
    """Display top N expenses."""
    print("=" * 60)
    print(f"TOP {n} EXPENSES")
    print("=" * 60)
    
    top = df.nlargest(n, 'Amount(Rs)')[['Date', 'Category', 'Amount(Rs)', 'Description']]
    top['Date'] = top['Date'].dt.date
    print(top.to_string(index=False))
    print()

def prepare_weekly_data(df):
    """
    Prepare weekly aggregated data for each category.
    Returns a DataFrame with weekly totals by category.
    """
    # -----------------------------
    # PREPROCESSING (FEATURE ENGINEERING)
    # -----------------------------
    # Create a copy to avoid modifying original
    df_weekly = df.copy()
    
    # Extract year and week number
    df_weekly['Year'] = df_weekly['Date'].dt.isocalendar().year
    df_weekly['Week'] = df_weekly['Date'].dt.isocalendar().week
    df_weekly['Year-Week'] = df_weekly['Year'].astype(str) + '-W' + df_weekly['Week'].astype(str).str.zfill(2)
    
    # Aggregate by week and category
    weekly_data = df_weekly.groupby(['Year-Week', 'Category'])['Amount(Rs)'].sum().reset_index()

    # Encoding step (for modeling): pivot turns "Category" into separate numeric columns.
    # This is similar to a one-hot encoded representation, but with weekly totals as values.
    weekly_data = weekly_data.pivot(index='Year-Week', columns='Category', values='Amount(Rs)').fillna(0)

    # Time-series cleaning: make the weekly index continuous (fill missing weeks with 0 spend).
    # Without this, the model sees irregular time steps and can learn misleading trends.
    if len(weekly_data.index) > 0:
        start = _year_week_to_monday_date(str(weekly_data.index.min()))
        end = _year_week_to_monday_date(str(weekly_data.index.max()))
        all_mondays = pd.date_range(start=start, end=end, freq='W-MON')
        full_index = [_monday_date_to_year_week_label(d.to_pydatetime()) for d in all_mondays]
        weekly_data = weekly_data.reindex(full_index, fill_value=0)
    
    return weekly_data

def predict_next_week_expenses(df):
    """
    Predict next week's expenses for each category using non-linear methods.
    Uses recent weekly data to forecast the next week.
    """
    print("=" * 60)
    print("PREDICTING NEXT WEEK'S EXPENSES")
    print("=" * 60)
    
    # Get the last date in the dataset
    last_date = df['Date'].max()
    next_week_start = last_date + timedelta(days=(7 - last_date.weekday()))
    
    # Prepare weekly data (includes preprocessing: pivot encoding + missing-week filling)
    weekly_data = prepare_weekly_data(df)
    
    if len(weekly_data) < 2:
        print("Insufficient data for prediction. Using category averages.")
        predictions = df.groupby('Category')['Amount(Rs)'].mean().to_dict()
        prediction_df = pd.DataFrame({
            'Category': list(predictions.keys()),
            'Predicted Amount (Rs)': list(predictions.values())
        })
        print(prediction_df.to_string(index=False))
        return prediction_df, next_week_start
    
    # Get unique categories
    categories = weekly_data.columns.tolist()
    predictions = {}
    prediction_details = {}
    
    for category in categories:
        category_weekly = weekly_data[category].values
        
        # Skip if category has no data or all zeros
        if len(category_weekly) == 0 or category_weekly.sum() == 0:
            # Use overall average for this category
            avg_expense = df[df['Category'] == category]['Amount(Rs)'].mean()
            predictions[category] = max(0, avg_expense) if not pd.isna(avg_expense) else 0
            prediction_details[category] = 'Average'
            continue
        
        # Need at least 2 weeks of data for prediction
        if len(category_weekly) < 2:
            # Use the single value or average
            predictions[category] = category_weekly[0] if len(category_weekly) == 1 else df[df['Category'] == category]['Amount(Rs)'].mean()
            prediction_details[category] = 'Single value'
            continue
        
        # Use recent weeks for prediction (use last 8 weeks if available, otherwise all available)
        n_weeks = min(8, len(category_weekly))
        recent_weeks = category_weekly[-n_weeks:]
        
        # Prepare features: use week index positions as the single numeric feature.
        # Normalization/scaling is not required here because:
        # - There is only one feature (week index).
        # - We predict in the original currency unit (Rs), so we keep y unscaled.
        X = np.arange(len(recent_weeks)).reshape(-1, 1)
        y = recent_weeks
        
        # Train model (SVR for non-linear patterns; Bayesian Ridge if very small)
        try:
            if len(recent_weeks) < 5:
                model = BayesianRidge()
                model.fit(X, y)
                model_label = f'Bayesian Ridge (based on {n_weeks} weeks)'
            else:
                model = SVR(kernel='rbf', C=1.0, epsilon=0.1)
                model.fit(X, y)
                model_label = f'SVR (RBF kernel) (based on {n_weeks} weeks)'

            # Predict next week (next week number)
            next_week_num = len(recent_weeks)
            predicted = model.predict([[next_week_num]])[0]
            predictions[category] = max(0, predicted)  # Ensure non-negative
            prediction_details[category] = model_label
        except:
            # Fallback to weighted average (more weight to recent weeks)
            weights = np.arange(1, len(recent_weeks) + 1)
            weighted_avg = np.average(recent_weeks, weights=weights)
            predictions[category] = max(0, weighted_avg)
            prediction_details[category] = f'Weighted Average (based on {n_weeks} weeks)'
    
    # Create prediction DataFrame
    prediction_df = pd.DataFrame({
        'Category': list(predictions.keys()),
        'Predicted Amount (Rs)': [round(val, 2) for val in predictions.values()],
        'Method': [prediction_details[cat] for cat in predictions.keys()]
    }).sort_values('Predicted Amount (Rs)', ascending=False)
    
    # Display predictions
    print(f"\nPrediction for week starting: {next_week_start.strftime('%Y-%m-%d')}")
    print(f"Based on data until: {last_date.strftime('%Y-%m-%d')}\n")
    print(prediction_df.to_string(index=False))
    print(f"\nTotal predicted expenses for next week: Rs. {prediction_df['Predicted Amount (Rs)'].sum():,.2f}")
    print()
    
    return prediction_df, next_week_start

def plot_predictions(prediction_df):
    """Create visualization of predicted expenses."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Bar chart of predicted expenses
    prediction_df_sorted = prediction_df.sort_values('Predicted Amount (Rs)', ascending=True)
    axes[0].barh(prediction_df_sorted['Category'], prediction_df_sorted['Predicted Amount (Rs)'], color='steelblue')
    axes[0].set_title('Predicted Expenses for Next Week by Category', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Predicted Amount (Rs)', fontsize=12)
    axes[0].set_ylabel('Category', fontsize=12)
    axes[0].grid(axis='x', alpha=0.3)
    
    # Add value labels on bars
    for i, v in enumerate(prediction_df_sorted['Predicted Amount (Rs)']):
        axes[0].text(v + max(prediction_df_sorted['Predicted Amount (Rs)']) * 0.01, i, f'Rs. {v:,.0f}', 
                    va='center', fontsize=9)
    
    # Pie chart of predicted expenses
    axes[1].pie(prediction_df['Predicted Amount (Rs)'], labels=prediction_df['Category'], 
                autopct='%1.1f%%', startangle=90)
    axes[1].set_title('Predicted Expense Distribution', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('predicted_expenses.png', dpi=300, bbox_inches='tight')
    print("Saved plot: predicted_expenses.png")
    plt.show()

def prepare_features_for_modeling(weekly_data, category):
    """
    Prepare multiple features for modeling a specific category's expenses.
    This creates a richer feature set for better explainability.
    
    Features created:
    - week_index: Sequential week number (temporal feature)
    - month: Month of the year (seasonality)
    - prev_week: Previous week's spending (autocorrelation)
    - rolling_mean_4w: 4-week rolling average (trend)
    - rolling_std_4w: 4-week rolling standard deviation (volatility)
    """
    # Extract the category's weekly spending
    category_data = weekly_data[category].copy()
    
    # Create feature DataFrame
    features_df = pd.DataFrame({
        'week_index': range(len(category_data)),
        'spending': category_data.values
    })
    
    # Add month feature (extract from week labels)
    features_df['month'] = features_df['week_index'].apply(
        lambda x: _year_week_to_monday_date(weekly_data.index[x]).month
    )
    
    # Previous week spending (lag feature)
    features_df['prev_week'] = features_df['spending'].shift(1).fillna(0)
    
    # Rolling statistics (trend and volatility features)
    features_df['rolling_mean_4w'] = features_df['spending'].rolling(window=4, min_periods=1).mean()
    features_df['rolling_std_4w'] = features_df['spending'].rolling(window=4, min_periods=1).std().fillna(0)
    
    # Remove rows with NaN (from rolling calculations)
    features_df = features_df.dropna().reset_index(drop=True)
    
    # Prepare X (features) and y (target)
    feature_cols = ['week_index', 'month', 'prev_week', 'rolling_mean_4w', 'rolling_std_4w']
    X = features_df[feature_cols].values
    y = features_df['spending'].values
    
    return X, y, feature_cols, features_df

def train_explainable_model(X, y, feature_names):
    """
    Train a Bayesian Ridge model for explainability.
    Bayesian Ridge provides coefficients that can be interpreted as feature importance.
    """
    model = BayesianRidge()
    model.fit(X, y)
    model_type = 'BayesianRidge'
    
    return model, model_type

def analyze_feature_importance(model, feature_names, model_type):
    """
    Analyze and visualize feature importance from the trained model.
    This shows which features are most influential in predictions.
    """
    print("=" * 60)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("=" * 60)
    
    # For Bayesian Ridge, use absolute coefficients as importance
    importances = np.abs(model.coef_)
    # Normalize to sum to 1
    importances = importances / importances.sum()
    
    # Create importance DataFrame
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values('Importance', ascending=False)
    
    print("\nFeature Importance Scores:")
    print(importance_df.to_string(index=False))
    print()
    
    # Visualize feature importance
    plt.figure(figsize=(10, 6))
    bars = plt.barh(importance_df['Feature'], importance_df['Importance'], color='steelblue')
    plt.xlabel('Importance Score', fontsize=12)
    plt.title('Feature Importance Analysis', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()  # Highest importance at top
    plt.grid(axis='x', alpha=0.3)
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, importance_df['Importance'])):
        plt.text(val + 0.01, i, f'{val:.3f}', va='center', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    print("Saved plot: feature_importance.png")
    plt.show()
    
    return importance_df

def shap_explainability_analysis(model, X_sample, feature_names, category_name):
    """
    Perform SHAP (SHapley Additive exPlanations) analysis.
    SHAP values explain the contribution of each feature to each prediction.
    """
    if not SHAP_AVAILABLE:
        print("\n" + "=" * 60)
        print("SHAP EXPLAINABILITY ANALYSIS")
        print("=" * 60)
        print("\nSHAP library not available. Skipping SHAP analysis.")
        print("Install with: pip install shap")
        return None
    
    print("=" * 60)
    print(f"SHAP EXPLAINABILITY ANALYSIS - {category_name}")
    print("=" * 60)
    
    try:
        # Create SHAP explainer
        # Use LinearExplainer for Bayesian Ridge
        explainer = shap.LinearExplainer(model, X_sample)
        
        # Calculate SHAP values
        shap_values = explainer.shap_values(X_sample)
        
        # Summary plot
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values, X_sample, feature_names=feature_names, show=False)
        plt.title(f'SHAP Summary Plot - {category_name}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'shap_summary_{category_name.replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
        print(f"\nSaved plot: shap_summary_{category_name.replace(' ', '_')}.png")
        plt.show()
        
        # Bar plot of mean SHAP values
        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values, X_sample, feature_names=feature_names, 
                         plot_type="bar", show=False)
        plt.title(f'SHAP Feature Importance - {category_name}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'shap_bar_{category_name.replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
        print(f"Saved plot: shap_bar_{category_name.replace(' ', '_')}.png")
        plt.show()
        
        # Calculate mean absolute SHAP values for each feature
        mean_shap = np.abs(shap_values).mean(axis=0)
        shap_importance = pd.DataFrame({
            'Feature': feature_names,
            'Mean |SHAP Value|': mean_shap
        }).sort_values('Mean |SHAP Value|', ascending=False)
        
        print("\nMean Absolute SHAP Values (higher = more influential):")
        print(shap_importance.to_string(index=False))
        print()
        
        return shap_values, shap_importance
        
    except Exception as e:
        print(f"\nError in SHAP analysis: {e}")
        print("Continuing with other explainability methods...")
        return None

def partial_dependence_analysis(model, X, feature_names, category_name):
    """
    Create Partial Dependence Plots (PDP) to show how each feature affects predictions.
    PDP shows the marginal effect of a feature on the predicted outcome.
    """
    print("=" * 60)
    print(f"PARTIAL DEPENDENCE ANALYSIS - {category_name}")
    print("=" * 60)
    
    try:
        # Create PDP for each feature
        n_features = len(feature_names)
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.flatten()
        
        for i, feature in enumerate(feature_names):
            if i >= len(axes):
                break
                
            try:
                PartialDependenceDisplay.from_estimator(
                    model, X, [i], feature_names=feature_names,
                    ax=axes[i], grid_resolution=20
                )
                axes[i].set_title(f'PDP: {feature}', fontsize=12, fontweight='bold')
            except Exception as e:
                axes[i].text(0.5, 0.5, f'Error plotting {feature}', 
                           ha='center', va='center', transform=axes[i].transAxes)
                axes[i].set_title(f'PDP: {feature} (Error)', fontsize=12)
        
        # Hide unused subplots
        for i in range(len(feature_names), len(axes)):
            axes[i].axis('off')
        
        plt.suptitle(f'Partial Dependence Plots - {category_name}', 
                    fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        plt.savefig(f'pdp_{category_name.replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
        print(f"\nSaved plot: pdp_{category_name.replace(' ', '_')}.png")
        plt.show()
        
    except Exception as e:
        print(f"\nError creating PDP: {e}")
        print("This may occur with small datasets or certain model types.")

def explain_model_insights(importance_df, category_name, model_type):
    """
    Provide human-readable explanations of what the model has learned.
    """
    print("=" * 60)
    print(f"MODEL INSIGHTS & INTERPRETATION - {category_name}")
    print("=" * 60)
    
    print(f"\nModel Type: {model_type}")
    print(f"\nWhat the model has learned:")
    print("-" * 60)
    
    top_feature = importance_df.iloc[0]
    print(f"\n1. Most Influential Feature: {top_feature['Feature']}")
    print(f"   - Importance Score: {top_feature['Importance']:.3f}")
    
    if top_feature['Feature'] == 'prev_week':
        print("   - Interpretation: The model learned that last week's spending is the")
        print("     strongest predictor. This suggests spending patterns have strong")
        print("     autocorrelation (spending tends to persist week-to-week).")
    elif top_feature['Feature'] == 'rolling_mean_4w':
        print("   - Interpretation: The model learned that the 4-week average spending")
        print("     is most important. This indicates the model captures medium-term")
        print("     spending trends rather than just recent spikes.")
    elif top_feature['Feature'] == 'week_index':
        print("   - Interpretation: The model learned a linear time trend, suggesting")
        print("     spending is increasing or decreasing over time.")
    elif top_feature['Feature'] == 'month':
        print("   - Interpretation: The model learned seasonal patterns, with spending")
        print("     varying by month of the year.")
    elif top_feature['Feature'] == 'rolling_std_4w':
        print("   - Interpretation: The model learned that spending volatility matters,")
        print("     suggesting it adapts predictions based on how consistent spending is.")
    
    print(f"\n2. Feature Importance Ranking:")
    for idx, row in importance_df.iterrows():
        print(f"   {idx + 1}. {row['Feature']}: {row['Importance']:.3f}")
    
    print(f"\n3. Model Behavior Alignment with Domain Knowledge:")
    print("-" * 60)
    
    # Check if model aligns with expected behavior
    if importance_df.iloc[0]['Feature'] in ['prev_week', 'rolling_mean_4w']:
        print("   ✓ ALIGNED: The model correctly identifies that past spending patterns")
        print("     are predictive of future spending, which aligns with financial")
        print("     behavior where spending habits persist over time.")
    else:
        print("   ⚠ PARTIALLY ALIGNED: The model relies more on temporal trends than")
        print("     historical patterns. This may indicate strong seasonal effects or")
        print("     a changing spending pattern over time.")
    
    if 'month' in importance_df['Feature'].values:
        month_importance = importance_df[importance_df['Feature'] == 'month']['Importance'].iloc[0]
        if month_importance > 0.15:
            print("   ✓ ALIGNED: The model detected seasonal patterns (month effects),")
            print("     which is common in expense data (e.g., higher spending during")
            print("     holidays, end of year, etc.).")
    
    print(f"\n4. Recommendations:")
    print("-" * 60)
    print("   - Monitor the top features identified by the model for better predictions")
    print("   - If 'prev_week' is important, focus on breaking spending habits to reduce expenses")
    print("   - If 'month' is important, plan budgets around seasonal patterns")
    print("   - Use rolling averages to smooth out week-to-week volatility")
    print()

def comprehensive_explainability_analysis(df):
    """
    Perform comprehensive explainability analysis on the expense prediction model.
    This includes feature importance, SHAP values, and Partial Dependence Plots.
    """
    print("\n" + "=" * 60)
    print("COMPREHENSIVE MODEL EXPLAINABILITY ANALYSIS")
    print("=" * 60 + "\n")
    
    # Prepare weekly data
    weekly_data = prepare_weekly_data(df)
    
    if len(weekly_data) < 5:
        print("Insufficient data for comprehensive explainability analysis.")
        print("Need at least 5 weeks of data.")
        return
    
    # Get categories with sufficient data
    categories = [col for col in weekly_data.columns 
                  if weekly_data[col].sum() > 0 and (weekly_data[col] > 0).sum() >= 5]
    
    if not categories:
        print("No categories with sufficient data for explainability analysis.")
        return
    
    # Analyze top 3 categories by total spending
    category_totals = weekly_data[categories].sum().sort_values(ascending=False)
    top_categories = category_totals.head(3).index.tolist()
    
    print(f"Analyzing top {len(top_categories)} categories: {', '.join(top_categories)}\n")
    
    all_results = {}
    
    for category in top_categories:
        print("\n" + "=" * 60)
        print(f"ANALYZING CATEGORY: {category.upper()}")
        print("=" * 60)
        
        # Prepare features
        X, y, feature_names, features_df = prepare_features_for_modeling(weekly_data, category)
        
        if len(X) < 3:
            print(f"Insufficient data for {category}. Skipping...")
            continue
        
        # Train model
        model, model_type = train_explainable_model(X, y, feature_names)
        print(f"\nTrained {model_type} model with {len(X)} samples and {len(feature_names)} features.")
        
        # Feature importance
        importance_df = analyze_feature_importance(model, feature_names, model_type)
        all_results[category] = {'importance': importance_df, 'model': model, 'model_type': model_type}
        
        # SHAP analysis (use sample for efficiency)
        sample_size = min(20, len(X))
        X_sample = X[:sample_size] if len(X) > sample_size else X
        shap_result = shap_explainability_analysis(model, X_sample, feature_names, category)
        if shap_result:
            all_results[category]['shap'] = shap_result[1]  # Store importance DataFrame
        
        # Partial Dependence Plots
        partial_dependence_analysis(model, X, feature_names, category)
        
        # Model insights
        explain_model_insights(importance_df, category, model_type)
    
    return all_results

def main():
    """Main function to run the expense analyzer."""
    print("\n" + "=" * 60)
    print("EXPENSE DATA ANALYZER")
    print("=" * 60 + "\n")
    
    # Load data
    try:
        df = load_expenses('expenses.csv')
        print(f"Successfully loaded {len(df)} expense records.\n")
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # Preprocessing summary (for your assignment write-up / understanding)
    # - Cleaning: parse Date, clean Amount(Rs), handle missing Description, standardize Category text
    # - Feature engineering: aggregate to weekly totals per category
    # - Encoding: pivot weekly data so each Category becomes a numeric column
    # - Time-series cleaning: fill missing weeks with 0s so the model sees a continuous timeline
    
    # Perform analyses
    basic_statistics(df)
    category_stats = category_analysis(df)
    monthly_stats = monthly_analysis(df)
    top_expenses(df, 10)
    
    # Predict next week's expenses
    prediction_df, next_week_start = predict_next_week_expenses(df)
    
    # Create visualizations
    print("=" * 60)
    print("GENERATING VISUALIZATIONS...")
    print("=" * 60)
    plot_category_expenses(category_stats)
    plot_monthly_trends(monthly_stats)
    plot_predictions(prediction_df)
    
    # Comprehensive Explainability Analysis
    explainability_results = comprehensive_explainability_analysis(df)
    
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE!")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()

