# xgboost_model.py
import pandas as pd
import numpy as np
import re
try:
    import dashboard as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("XGBoost not available. Install with: pip install xgboost")


def predict_xgboost_risk(df, top_n=10, forecast_years=1):
    """
    Advanced prediction using XGBoost with feature engineering
    
    Args:
        df: DataFrame with crime data
        top_n: Number of top areas to return
        forecast_years: How many years ahead to predict
    
    Returns:
        DataFrame with XGBoost predictions sorted by predicted future risk
    """
    if not XGBOOST_AVAILABLE:
        raise ImportError("XGBoost is not installed. Run: pip install xgboost")
    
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
    
    # Extract numeric year values
    year_numbers = []
    for col in year_cols:
        match = re.search(r'20\d{2}', col)
        if match:
            year_numbers.append(int(match.group()))
    
    if len(year_numbers) == 0:
        year_numbers = list(range(len(year_cols)))
    
    predictions_list = []
    
    # For each area, use XGBoost to predict
    for idx, row in df.iterrows():
        y = row[year_cols].values
        y = pd.to_numeric(y, errors='coerce')
        y = np.nan_to_num(y, nan=0)
        
        if np.sum(y) == 0 or len(y) < 3:
            continue
        
        # Feature engineering for XGBoost
        X_train = []
        y_train = []
        
        for i in range(len(y)):
            features = {
                'year': year_numbers[i],
                'incidents': y[i],
                'rolling_avg_2': np.mean(y[max(0, i-1):i+1]),
                'rolling_avg_3': np.mean(y[max(0, i-2):i+1]),
                'trend': y[i] - y[i-1] if i > 0 else 0,
                'acceleration': (y[i] - y[i-1]) - (y[i-1] - y[i-2]) if i > 1 else 0,
                'year_on_year_change': (y[i] - y[i-1]) / (y[i-1] + 1) if i > 0 else 0,
                'volatility': np.std(y[max(0, i-2):i+1]),
                'max_last_3': np.max(y[max(0, i-2):i+1]),
                'min_last_3': np.min(y[max(0, i-2):i+1])
            }
            X_train.append(list(features.values()))
            y_train.append(y[i])
        
        X_train = np.array(X_train)
        y_train = np.array(y_train)
        
        # Train XGBoost model with optimal hyperparameters
        model = xgb.XGBRegressor(
            n_estimators=50,
            max_depth=3,
            learning_rate=0.1,
            objective='reg:squarederror',
            random_state=42,
            verbosity=0
        )
        
        model.fit(X_train, y_train)
        
        # Predict future
        future_year = year_numbers[-1] + forecast_years
        last_incidents = y[-1]
        last_features = {
            'year': future_year,
            'incidents': last_incidents,
            'rolling_avg_2': np.mean(y[-2:]),
            'rolling_avg_3': np.mean(y[-3:]),
            'trend': y[-1] - y[-2],
            'acceleration': (y[-1] - y[-2]) - (y[-2] - y[-3]),
            'year_on_year_change': (y[-1] - y[-2]) / (y[-2] + 1),
            'volatility': np.std(y[-3:]),
            'max_last_3': np.max(y[-3:]),
            'min_last_3': np.min(y[-3:])
        }
        
        X_future = np.array([list(last_features.values())])
        predicted_future = model.predict(X_future)[0]
        
        # Calculate additional metrics
        current_avg = np.mean(y[-3:])
        trend_slope = (y[-1] - y[0]) / len(y)
        recent_max = np.max(y[-3:])
        volatility = np.std(y)
        
        # Get feature importance
        feature_importance = dict(zip(
            ['year', 'incidents', 'rolling_avg_2', 'rolling_avg_3', 'trend', 
             'acceleration', 'yoy_change', 'volatility', 'max_last_3', 'min_last_3'],
            model.feature_importances_
        ))
        
        predictions_list.append({
            'Province': row.get('Province', 'Unknown'),
            'Station': row.get('Station', 'Unknown'),
            'Current_Avg_Last_3_Years': current_avg,
            'Predicted_Future_Incidents': max(0, predicted_future),
            'Trend_Slope': trend_slope,
            'Recent_Peak': recent_max,
            'Volatility': volatility,
            'Historical_Data': y.tolist(),
            'Feature_Importance': feature_importance
        })
    
    predictions_df = pd.DataFrame(predictions_list)
    
    # Calculate final risk score with volatility consideration
    predictions_df['Predictive_Risk_Score'] = (
        0.60 * predictions_df['Predicted_Future_Incidents'] +
        0.20 * predictions_df['Trend_Slope'] * 100 +
        0.10 * predictions_df['Recent_Peak'] +
        0.10 * predictions_df['Volatility'] * 10
    )
    
    return predictions_df.sort_values('Predictive_Risk_Score', ascending=False).head(top_n)


def get_model_performance_metrics(df, predictions_df):
    """
    Calculate performance metrics for the XGBoost model
    
    Args:
        df: Original DataFrame
        predictions_df: DataFrame with predictions
        
    Returns:
        Dictionary with performance metrics
    """
    # Extract year columns
    year_cols = [col for col in df.columns if re.match(r'^20\d{2}', str(col))]
    year_cols = sorted(year_cols)
    
    # Calculate baseline metrics
    total_incidents = df[year_cols].sum().sum()
    avg_annual_incidents = df[year_cols].mean().mean()
    
    # Prediction metrics
    total_predicted = predictions_df['Predicted_Future_Incidents'].sum()
    avg_predicted = predictions_df['Predicted_Future_Incidents'].mean()
    
    # Trend analysis
    increasing_trends = (predictions_df['Trend_Slope'] > 0).sum()
    decreasing_trends = (predictions_df['Trend_Slope'] < 0).sum()
    
    # Volatility analysis
    high_volatility = (predictions_df['Volatility'] > predictions_df['Volatility'].median()).sum()
    
    return {
        'total_historical_incidents': total_incidents,
        'avg_annual_incidents': avg_annual_incidents,
        'total_predicted_incidents': total_predicted,
        'avg_predicted_incidents': avg_predicted,
        'increasing_trends': increasing_trends,
        'decreasing_trends': decreasing_trends,
        'high_volatility_areas': high_volatility,
        'prediction_change_pct': ((total_predicted - total_incidents) / total_incidents * 100) if total_incidents > 0 else 0
    }


def get_top_features_by_area(predictions_df):
    """
    Extract the most important features for each predicted area
    
    Args:
        predictions_df: DataFrame with predictions including Feature_Importance
        
    Returns:
        DataFrame with top features per area
    """
    feature_analysis = []
    
    for idx, row in predictions_df.iterrows():
        if 'Feature_Importance' in row and row['Feature_Importance']:
            importance = row['Feature_Importance']
            top_feature = max(importance.items(), key=lambda x: x[1])
            
            feature_analysis.append({
                'Station': row['Station'],
                'Province': row['Province'],
                'Top_Feature': top_feature[0],
                'Feature_Importance': top_feature[1],
                'Predicted_Risk': row['Predictive_Risk_Score']
            })
    
    return pd.DataFrame(feature_analysis)


def compare_with_baseline(df, predictions_df):
    """
    Compare XGBoost predictions with simple baseline (last year's data)
    
    Args:
        df: Original DataFrame
        predictions_df: DataFrame with XGBoost predictions
        
    Returns:
        DataFrame with comparison metrics
    """
    year_cols = [col for col in df.columns if re.match(r'^20\d{2}', str(col))]
    year_cols = sorted(year_cols)
    
    if len(year_cols) == 0:
        return None
    
    # Get last year's actual data
    last_year_col = year_cols[-1]
    
    comparison = []
    for idx, row in predictions_df.iterrows():
        station = row['Station']
        
        # Find matching row in original df
        original_row = df[df['Station'] == station]
        if len(original_row) > 0:
            last_year_actual = original_row[last_year_col].values[0]
            predicted = row['Predicted_Future_Incidents']
            
            comparison.append({
                'Station': station,
                'Province': row['Province'],
                'Last_Year_Actual': last_year_actual,
                'XGBoost_Prediction': predicted,
                'Difference': predicted - last_year_actual,
                'Percent_Change': ((predicted - last_year_actual) / (last_year_actual + 1)) * 100
            })
    
    return pd.DataFrame(comparison)


# Utility function to check if XGBoost is available
def is_xgboost_available():
    """Check if XGBoost is installed and available"""
    return XGBOOST_AVAILABLE