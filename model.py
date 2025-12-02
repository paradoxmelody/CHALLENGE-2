# model.py
import pandas as pd
import numpy as np
import re
from sklearn.linear_model import LinearRegression


def predict_historical_risk(df, top_n=10, alpha=0.95, beta=0.05):
    """
    Historical risk analysis using weighted scoring of volume and trend
    
    Args:
        df: DataFrame with crime data
        top_n: Number of top areas to return
        alpha: Weight for volume (default 0.95 - heavily favors volume)
        beta: Weight for trend (default 0.05)
    
    Returns:
        DataFrame with historical risk scores sorted by risk
    """
    df = df.copy()
    
    # Filter for HIJACKING only if Category column exists
    if 'Category' in df.columns:
        df = df[df['Category'].str.contains('carjacking|hijack', case=False, na=False)]
    
    # AUTO-DETECT year columns
    year_cols = [col for col in df.columns if re.match(r'^20\d{2}-20\d{2}$', str(col))]
    
    if len(year_cols) == 0:
        year_cols = [col for col in df.columns if re.match(r'^20\d{2}$', str(col))]
    
    if len(year_cols) == 0:
        year_cols = [col for col in df.columns if any(char.isdigit() for char in str(col)) 
                     and col not in ['Province', 'Station', 'Category', 'Total_Incidents']]
    
    if len(year_cols) == 0:
        raise ValueError(f"No year columns found! Available columns: {df.columns.tolist()}")
    
    year_cols = sorted(year_cols)
    
    # Split periods
    num_years = len(year_cols)
    mid_point = num_years // 2
    early_cols = year_cols[:mid_point]
    late_cols = year_cols[mid_point:]
    
    # Feature engineering
    df['Avg_Annual_Incidents'] = df[year_cols].mean(axis=1)
    df['Avg_Early_Period'] = df[early_cols].mean(axis=1)
    df['Avg_Late_Period'] = df[late_cols].mean(axis=1)
    df['Hijack_Trend'] = df['Avg_Late_Period'] - df['Avg_Early_Period']
    
    # Weighted risk score - HEAVILY WEIGHTED TOWARD VOLUME
    df['Predictive_Risk_Score'] = (
        alpha * df['Avg_Annual_Incidents'] + 
        beta * df['Hijack_Trend']
    )
    
    # Return top N
    return df.sort_values('Predictive_Risk_Score', ascending=False).head(top_n)


def predict_high_risk_areas(df, top_n=10, forecast_years=1):
    """
    ACTUALLY PREDICTS future high-risk areas using linear regression on historical trends
    
    Args:
        df: DataFrame with crime data
        top_n: Number of top areas to return
        forecast_years: How many years ahead to predict (default 1)
    
    Returns:
        DataFrame with PREDICTIONS sorted by predicted future risk
    """
    df = df.copy()
    
    # Filter for HIJACKING only if Category column exists
    if 'Category' in df.columns:
        df = df[df['Category'].str.contains('carjacking|hijack', case=False, na=False)]
    
    # AUTO-DETECT year columns
    year_cols = [col for col in df.columns if re.match(r'^20\d{2}-20\d{2}$', str(col))]
    
    if len(year_cols) == 0:
        year_cols = [col for col in df.columns if re.match(r'^20\d{2}$', str(col))]
    
    if len(year_cols) == 0:
        year_cols = [col for col in df.columns if any(char.isdigit() for char in str(col)) 
                     and col not in ['Province', 'Station', 'Category', 'Total_Incidents']]
    
    if len(year_cols) == 0:
        raise ValueError(f"No year columns found! Available columns: {df.columns.tolist()}")
    
    year_cols = sorted(year_cols)
    
    # Extract numeric year values for regression
    year_numbers = []
    for col in year_cols:
        match = re.search(r'20\d{2}', col)
        if match:
            year_numbers.append(int(match.group()))
    
    if len(year_numbers) == 0:
        year_numbers = list(range(len(year_cols)))
    
    X = np.array(year_numbers).reshape(-1, 1)
    future_year = year_numbers[-1] + forecast_years
    X_future = np.array([[future_year]])
    
    predictions_list = []
    
    # For each area, fit a trend line and predict future value
    for idx, row in df.iterrows():
        y = row[year_cols].values
        
        # Convert to numeric, coerce errors to NaN
        y = pd.to_numeric(y, errors='coerce')
        
        # Handle missing values
        y = np.nan_to_num(y, nan=0)
        
        # Skip if all zeros or missing
        if np.sum(y) == 0:
            continue
        
        # Fit linear regression to predict trend
        model = LinearRegression()
        model.fit(X, y)
        
        # Predict future value
        predicted_future = model.predict(X_future)[0]
        
        # Calculate additional metrics
        current_avg = np.mean(y[-3:]) if len(y) >= 3 else np.mean(y)  # Last 3 years avg
        trend_slope = model.coef_[0]
        recent_max = np.max(y[-3:]) if len(y) >= 3 else np.max(y)
        
        predictions_list.append({
            'Province': row.get('Province', 'Unknown'),
            'Station': row.get('Station', 'Unknown'),
            'Current_Avg_Last_3_Years': current_avg,
            'Predicted_Future_Incidents': max(0, predicted_future),  # Can't be negative
            'Trend_Slope': trend_slope,
            'Recent_Peak': recent_max,
            'Historical_Data': y.tolist()
        })
    
    predictions_df = pd.DataFrame(predictions_list)
    
    # Calculate final risk score combining prediction with trend
    predictions_df['Predictive_Risk_Score'] = (
        0.7 * predictions_df['Predicted_Future_Incidents'] +
        0.2 * predictions_df['Trend_Slope'] * 100 +  # Scale trend
        0.1 * predictions_df['Recent_Peak']
    )
    
    # Sort by predicted future risk
    return predictions_df.sort_values('Predictive_Risk_Score', ascending=False).head(top_n)


def get_risk_level(score, all_scores):
    """Categorize risk level"""
    if len(all_scores) == 0:
        return "UNKNOWN"
    
    percentile = (all_scores < score).sum() / len(all_scores) * 100
    if percentile >= 90:
        return "CRITICAL"
    elif percentile >= 75:
        return "HIGH"
    elif percentile >= 50:
        return "MEDIUM"
    else:
        return "LOW"