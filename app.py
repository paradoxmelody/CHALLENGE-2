import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from model import predict_high_risk_areas, predict_historical_risk, get_risk_level
from xgboost_model import predict_xgboost_risk, is_xgboost_available, get_model_performance_metrics
import re

# Page config
st.set_page_config(
    page_title="Robert - Vehicle Hijacking Analysis",
    layout="wide"
)

# Navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select Analysis Type:",
    ["Historical Analysis", "Linear Regression", "XGBoost Model", "Model Comparison"]
)

# Load data
@st.cache_data
def load_data():
    return pd.read_csv('Datasets\Cleaned_SouthAfricaCrimeStats.csv')

try:
    df = load_data()
    
    # Detect year columns
    year_cols = [col for col in df.columns if re.match(r'^20\d{2}-20\d{2}$', str(col))]
    if len(year_cols) == 0:
        year_cols = [col for col in df.columns if re.match(r'^20\d{2}$', str(col))]
    
    #   HISTORICAL ANALYSIS PAGE  
    if page == "Historical Analysis":
        st.markdown('<h1>Vehicle Hijacking Historical Risk Analysis</h1>', unsafe_allow_html=True)
        st.markdown("---")
        
        # Sidebar controls
        st.sidebar.header("Historical Settings")
        top_n = st.sidebar.slider('Number of areas to display:', 5, 50, 10, key='hist_top_n')
        
        st.sidebar.markdown("### Model Weights")
        alpha = st.sidebar.slider("Volume Weight:", 0.0, 1.0, 0.95, 0.05, key='hist_alpha')
        beta = 1 - alpha
        st.sidebar.write(f"Trend Weight: {beta:.2f}")
        
        viz_type = st.sidebar.radio(
            "Visualization Style:",
            ["Interactive (Plotly)", "Classic (Matplotlib)", "Both"],
            key='hist_viz'
        )
        
        # Get historical predictions
        with st.spinner('Calculating historical risk scores...'):
            predictions = predict_historical_risk(df, top_n=top_n, alpha=alpha, beta=beta)
        
        # Key Metrics
        st.subheader("Key Statistics")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Highest Risk Score", f"{predictions['Predictive_Risk_Score'].max():.1f}")
        
        with col2:
            st.metric("Average Risk Score", f"{predictions['Predictive_Risk_Score'].mean():.1f}")
        
        with col3:
            increasing_trend = (predictions['Hijack_Trend'] > 0).sum()
            st.metric("Areas with Rising Trend", f"{increasing_trend}/{len(predictions)}")
        
        with col4:
            st.metric("Total Areas Analyzed", len(df))
        
        st.markdown("---")
        
        # Province Comparison
        st.subheader("Province Comparison: Gauteng vs Western Cape")
        
        col1, col2 = st.columns(2)
        
        with col1:
            gauteng_data = predictions[predictions['Province'] == 'Gauteng']
            if len(gauteng_data) > 0:
                st.metric("Gauteng Top Risk Score", f"{gauteng_data['Predictive_Risk_Score'].max():.2f}")
                st.dataframe(gauteng_data[['Station', 'Avg_Annual_Incidents', 'Hijack_Trend', 'Predictive_Risk_Score']])
            else:
                st.warning("No Gauteng areas in top rankings")
        
        with col2:
            wc_data = predictions[predictions['Province'] == 'Western Cape']
            if len(wc_data) > 0:
                st.metric("Western Cape Top Risk Score", f"{wc_data['Predictive_Risk_Score'].max():.2f}")
                st.dataframe(wc_data[['Station', 'Avg_Annual_Incidents', 'Hijack_Trend', 'Predictive_Risk_Score']])
            else:
                st.info("No Western Cape areas in top rankings")
        
        st.markdown("---")
        
        # Top Risk Areas Visualization
        st.subheader(f"Top {top_n} High-Risk Areas")
        
        if viz_type in ["Interactive (Plotly)", "Both"]:
            fig = px.bar(
                predictions,
                y='Station',
                x='Predictive_Risk_Score',
                color='Province',
                orientation='h',
                hover_data=['Avg_Annual_Incidents', 'Hijack_Trend'],
                title=f'Historical Risk Ranking - Top {top_n} Areas'
            )
            fig.update_layout(height=500, xaxis_title="Risk Score", yaxis_title="Police Station")
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(fig, use_container_width=True)
        
        if viz_type in ["Classic (Matplotlib)", "Both"]:
            fig, ax = plt.subplots(figsize=(12, 8))
            
            provinces = predictions['Province'].unique()
            colors_map = {province: plt.cm.Set3(i) for i, province in enumerate(provinces)}
            colors = [colors_map[p] for p in predictions['Province']]
            
            ax.barh(range(len(predictions)), predictions['Predictive_Risk_Score'], color=colors)
            
            for i, (idx, row) in enumerate(predictions.iterrows()):
                ax.text(row['Predictive_Risk_Score'] + 0.5, i, f"{row['Predictive_Risk_Score']:.1f}", 
                       va='center', fontsize=10, fontweight='bold')
            
            y_labels = [f"{row['Station']} ({row['Province']})" for _, row in predictions.iterrows()]
            ax.set_yticks(range(len(y_labels)))
            ax.set_yticklabels(y_labels, fontsize=9)
            ax.set_xlabel('Risk Score', fontsize=12, fontweight='bold')
            ax.set_ylabel('Police Station (Province)', fontsize=12, fontweight='bold')
            ax.set_title(f'Top {top_n} Historical High-Risk Areas', fontsize=14, fontweight='bold')
            ax.grid(axis='x', alpha=0.3)
            ax.invert_yaxis()
            plt.tight_layout()
            st.pyplot(fig)
        
        st.markdown("---")
        
        # Volume vs Trend Scatter
        st.subheader("Risk Factor Analysis: Volume vs Trend")
        
        fig_scatter = px.scatter(
            predictions,
            x='Avg_Annual_Incidents',
            y='Hijack_Trend',
            size='Predictive_Risk_Score',
            color='Province',
            hover_name='Station',
            hover_data=['Predictive_Risk_Score'],
            labels={
                'Avg_Annual_Incidents': 'Average Annual Incidents',
                'Hijack_Trend': 'Trend (Change)'
            },
            title='Volume vs Trend Analysis'
        )
        fig_scatter.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
        fig_scatter.add_vline(x=predictions['Avg_Annual_Incidents'].median(), line_dash="dash", line_color="gray", opacity=0.5)
        fig_scatter.update_layout(height=500)
        st.plotly_chart(fig_scatter, use_container_width=True)
        
    # PREDICTIVE MODEL PAGE  
    elif page == "Linear Regression":
        st.markdown('<h1>Hi my name is Robert, and I\'m your predictor</h1>', unsafe_allow_html=True)
        st.markdown('<h3>Using Linear Regression to Predict Next Year\'s High-Risk Areas</h3>', unsafe_allow_html=True)
        st.markdown("---")
        
        # Sidebar controls
        st.sidebar.header("Prediction Settings")
        top_n = st.sidebar.slider('Number of areas to predict:', 5, 50, 10, key='pred_top_n')
        forecast_years = st.sidebar.slider('Years ahead to forecast:', 1, 5, 1, key='pred_years')
        
        st.sidebar.markdown("---")
        st.sidebar.markdown("How This Works")
        st.sidebar.info("""
        This model uses LINEAR REGRESSION on historical data to:
        1. Fit a trend line for each area
        2. PROJECT future incident counts
        3. Rank areas by predicted future risk
        
        This is ACTUAL PREDICTION, not just ranking current data.
        """)
        
        viz_type = st.sidebar.radio(
            "Visualization Style:",
            ["Interactive (Plotly)", "Classic (Matplotlib)", "Both"],
            key='pred_viz'
        )
        
        # Get predictions
        with st.spinner(f'Predicting high-risk areas for {forecast_years} year(s) ahead...'):
            predictions = predict_high_risk_areas(df, top_n=top_n, forecast_years=forecast_years)
        
        # Key Metrics
        st.subheader(f"Predicted High-Risk Areas ({forecast_years} Year(s) Ahead)")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Highest Predicted Risk", f"{predictions['Predictive_Risk_Score'].max():.1f}")
        
        with col2:
            max_pred = predictions['Predicted_Future_Incidents'].max()
            st.metric("Max Predicted Incidents", f"{max_pred:.0f}")
        
        with col3:
            increasing = (predictions['Trend_Slope'] > 0).sum()
            st.metric("Areas with Rising Trend", f"{increasing}/{len(predictions)}")
        
        with col4:
            st.metric("Total Areas Analyzed", len(df))
        
        st.markdown("---")
        
        # Province Comparison
        st.subheader("Province Comparison: Gauteng vs Western Cape")
        
        col1, col2 = st.columns(2)
        
        with col1:
            gauteng_data = predictions[predictions['Province'] == 'Gauteng']
            if len(gauteng_data) > 0:
                st.metric("Gauteng Highest Predicted Risk", f"{gauteng_data['Predictive_Risk_Score'].max():.2f}")
                st.dataframe(gauteng_data[['Station', 'Current_Avg_Last_3_Years', 'Predicted_Future_Incidents', 'Predictive_Risk_Score']].round(2))
            else:
                st.warning("No Gauteng areas in top predictions")
        
        with col2:
            wc_data = predictions[predictions['Province'] == 'Western Cape']
            if len(wc_data) > 0:
                st.metric("Western Cape Highest Predicted Risk", f"{wc_data['Predictive_Risk_Score'].max():.2f}")
                st.dataframe(wc_data[['Station', 'Current_Avg_Last_3_Years', 'Predicted_Future_Incidents', 'Predictive_Risk_Score']].round(2))
            else:
                st.info("No Western Cape areas in top predictions")
        
        st.markdown("---")
        
        # Top Risk Areas Visualization
        st.subheader(f"Top {top_n} Predicted High-Risk Areas")
        
        if viz_type in ["Interactive (Plotly)", "Both"]:
            fig = px.bar(
                predictions,
                y='Station',
                x='Predictive_Risk_Score',
                color='Province',
                orientation='h',
                hover_data=['Current_Avg_Last_3_Years', 'Predicted_Future_Incidents', 'Trend_Slope'],
                title=f'PREDICTED Risk Ranking - Top {top_n} Areas'
            )
            fig.update_layout(height=500, xaxis_title="Predicted Risk Score", yaxis_title="Police Station")
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(fig, use_container_width=True)
        
        if viz_type in ["Classic (Matplotlib)", "Both"]:
            fig, ax = plt.subplots(figsize=(12, 8))
            
            provinces = predictions['Province'].unique()
            colors_map = {province: plt.cm.Set3(i) for i, province in enumerate(provinces)}
            colors = [colors_map[p] for p in predictions['Province']]
            
            ax.barh(range(len(predictions)), predictions['Predictive_Risk_Score'], color=colors)
            
            for i, (idx, row) in enumerate(predictions.iterrows()):
                ax.text(row['Predictive_Risk_Score'] + 0.5, i, f"{row['Predictive_Risk_Score']:.1f}", 
                       va='center', fontsize=10, fontweight='bold')
            
            y_labels = [f"{row['Station']} ({row['Province']})" for _, row in predictions.iterrows()]
            ax.set_yticks(range(len(y_labels)))
            ax.set_yticklabels(y_labels, fontsize=9)
            ax.set_xlabel('Predicted Risk Score', fontsize=12, fontweight='bold')
            ax.set_ylabel('Police Station (Province)', fontsize=12, fontweight='bold')
            ax.set_title(f'Top {top_n} PREDICTED High-Risk Areas', fontsize=14, fontweight='bold')
            ax.grid(axis='x', alpha=0.3)
            ax.invert_yaxis()
            plt.tight_layout()
            st.pyplot(fig)
        
        st.markdown("---")
        
        # Current vs Predicted Scatter
        st.subheader("Current vs Predicted Future Incidents")
        
        fig_scatter = px.scatter(
            predictions,
            x='Current_Avg_Last_3_Years',
            y='Predicted_Future_Incidents',
            size='Predictive_Risk_Score',
            color='Province',
            hover_name='Station',
            hover_data=['Trend_Slope', 'Predictive_Risk_Score'],
            labels={
                'Current_Avg_Last_3_Years': 'Current Average (Last 3 Years)',
                'Predicted_Future_Incidents': 'Predicted Future Incidents'
            },
            title='Current State vs Future Prediction'
        )
        
        max_val = max(predictions['Current_Avg_Last_3_Years'].max(), predictions['Predicted_Future_Incidents'].max())
        fig_scatter.add_trace(go.Scatter(
            x=[0, max_val],
            y=[0, max_val],
            mode='lines',
            line=dict(dash='dash', color='gray'),
            name='No Change Line',
            showlegend=True
        ))
        
        fig_scatter.update_layout(height=500)
        st.plotly_chart(fig_scatter, use_container_width=True)
    
    #  XGBOOST MODEL PAGE  
    elif page == "XGBoost Model":
        st.markdown('<h1>XGBoost Advanced Prediction Model</h1>', unsafe_allow_html=True)
        st.markdown('<h3>Machine Learning with Feature Engineering</h3>', unsafe_allow_html=True)
        st.markdown("---")
        
        # Sidebar controls
        st.sidebar.header("XGBoost Settings")
        top_n = st.sidebar.slider('Number of areas to predict:', 5, 50, 10, key='xgb_top_n')
        forecast_years = st.sidebar.slider('Years ahead to forecast:', 1, 5, 1, key='xgb_years')
        
        st.sidebar.markdown("---")
        st.sidebar.markdown("About XGBoost")
        st.sidebar.info("""
        XGBoost uses advanced features:
        - Rolling averages
        - Trend acceleration
        - Volatility patterns
        - Year-over-year changes
        
        More sophisticated than linear regression.
        """)
        
        viz_type = st.sidebar.radio(
            "Visualization Style:",
            ["Interactive (Plotly)", "Classic (Matplotlib)", "Both"],
            key='xgb_viz'
        )
        
        # Get predictions
        with st.spinner(f'Training XGBoost model and predicting {forecast_years} year(s) ahead...'):
            try:
                predictions = predict_xgboost_risk(df, top_n=top_n, forecast_years=forecast_years)
            except ImportError as e:
                st.error(str(e))
                st.stop()
        
        # Key Metrics
        st.subheader(f"XGBoost Predictions ({forecast_years} Year(s) Ahead)")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Highest Predicted Risk", f"{predictions['Predictive_Risk_Score'].max():.1f}")
        
        with col2:
            max_pred = predictions['Predicted_Future_Incidents'].max()
            st.metric("Max Predicted Incidents", f"{max_pred:.0f}")
        
        with col3:
            increasing = (predictions['Trend_Slope'] > 0).sum()
            st.metric("Areas with Rising Trend", f"{increasing}/{len(predictions)}")
        
        with col4:
            avg_volatility = predictions['Volatility'].mean()
            st.metric("Average Volatility", f"{avg_volatility:.2f}")
        
        st.markdown("---")
        
        # Province Comparison
        st.subheader("Province Comparison: Gauteng vs Western Cape")
        
        col1, col2 = st.columns(2)
        
        with col1:
            gauteng_data = predictions[predictions['Province'] == 'Gauteng']
            if len(gauteng_data) > 0:
                st.metric("Gauteng Highest Predicted Risk", f"{gauteng_data['Predictive_Risk_Score'].max():.2f}")
                st.dataframe(gauteng_data[['Station', 'Current_Avg_Last_3_Years', 'Predicted_Future_Incidents', 'Volatility', 'Predictive_Risk_Score']].round(2))
            else:
                st.warning("No Gauteng areas in top predictions")
        
        with col2:
            wc_data = predictions[predictions['Province'] == 'Western Cape']
            if len(wc_data) > 0:
                st.metric("Western Cape Highest Predicted Risk", f"{wc_data['Predictive_Risk_Score'].max():.2f}")
                st.dataframe(wc_data[['Station', 'Current_Avg_Last_3_Years', 'Predicted_Future_Incidents', 'Volatility', 'Predictive_Risk_Score']].round(2))
            else:
                st.info("No Western Cape areas in top predictions")
        
        st.markdown("---")
        
        # Top Risk Areas Visualization
        st.subheader(f"Top {top_n} XGBoost Predicted High-Risk Areas")
        
        if viz_type in ["Interactive (Plotly)", "Both"]:
            fig = px.bar(
                predictions,
                y='Station',
                x='Predictive_Risk_Score',
                color='Province',
                orientation='h',
                hover_data=['Current_Avg_Last_3_Years', 'Predicted_Future_Incidents', 'Volatility'],
                title=f'XGBoost Risk Ranking - Top {top_n} Areas'
            )
            fig.update_layout(height=500, xaxis_title="Predicted Risk Score", yaxis_title="Police Station")
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(fig, use_container_width=True)
        
        if viz_type in ["Classic (Matplotlib)", "Both"]:
            fig, ax = plt.subplots(figsize=(12, 8))
            
            provinces = predictions['Province'].unique()
            colors_map = {province: plt.cm.Set3(i) for i, province in enumerate(provinces)}
            colors = [colors_map[p] for p in predictions['Province']]
            
            ax.barh(range(len(predictions)), predictions['Predictive_Risk_Score'], color=colors)
            
            for i, (idx, row) in enumerate(predictions.iterrows()):
                ax.text(row['Predictive_Risk_Score'] + 0.5, i, f"{row['Predictive_Risk_Score']:.1f}", 
                       va='center', fontsize=10, fontweight='bold')
            
            y_labels = [f"{row['Station']} ({row['Province']})" for _, row in predictions.iterrows()]
            ax.set_yticks(range(len(y_labels)))
            ax.set_yticklabels(y_labels, fontsize=9)
            ax.set_xlabel('XGBoost Risk Score', fontsize=12, fontweight='bold')
            ax.set_ylabel('Police Station (Province)', fontsize=12, fontweight='bold')
            ax.set_title(f'Top {top_n} XGBoost Predictions', fontsize=14, fontweight='bold')
            ax.grid(axis='x', alpha=0.3)
            ax.invert_yaxis()
            plt.tight_layout()
            st.pyplot(fig)
        
        st.markdown("---")
        
        # Volatility Analysis
        st.subheader("Volatility vs Predicted Risk")
        
        fig_vol = px.scatter(
            predictions,
            x='Volatility',
            y='Predicted_Future_Incidents',
            size='Predictive_Risk_Score',
            color='Province',
            hover_name='Station',
            hover_data=['Trend_Slope', 'Predictive_Risk_Score'],
            labels={
                'Volatility': 'Historical Volatility',
                'Predicted_Future_Incidents': 'Predicted Future Incidents'
            },
            title='Volatility vs Future Risk'
        )
        fig_vol.update_layout(height=500)
        st.plotly_chart(fig_vol, use_container_width=True)
        
        st.markdown("---")
        
        # Data Table
        st.subheader("Detailed XGBoost Prediction Data")
        display_df = predictions[[
            'Province', 'Station', 
            'Current_Avg_Last_3_Years', 
            'Predicted_Future_Incidents',
            'Trend_Slope',
            'Volatility',
            'Predictive_Risk_Score'
        ]].copy()
        display_df = display_df.round(2)
        
        display_df['Risk_Category'] = display_df['Predictive_Risk_Score'].apply(
            lambda x: get_risk_level(x, predictions['Predictive_Risk_Score'])
        )
        
        display_df = display_df[[
            'Risk_Category', 'Province', 'Station', 
            'Current_Avg_Last_3_Years', 
            'Predicted_Future_Incidents',
            'Trend_Slope',
            'Volatility',
            'Predictive_Risk_Score'
        ]]
        
        st.dataframe(display_df, use_container_width=True, hide_index=True)
        
        csv = display_df.to_csv(index=False)
        st.download_button("Download XGBoost Predictions (CSV)", csv, 'xgboost_predictions.csv', 'text/csv')
        
        st.markdown("---")
        
        with st.expander("About XGBoost Model"):
            st.markdown(f"""
            ### XGBoost Predictive Model
            
            **Features Used:**
            - Year index
            - Rolling averages (2 and 3 years)
            - Year-over-year trends
            - Acceleration (change in trend)
            - Volatility measures
            - Recent peaks and troughs
            
            **Risk Score Formula:**
            ```
            Risk Score = 0.60 × Predicted_Incidents + 
                        0.20 × Trend_Slope + 
                        0.10 × Recent_Peak +
                        0.10 × Volatility
            ```
            
            **Why XGBoost:**
            - Captures non-linear patterns
            - Handles complex feature interactions
            - More robust to outliers than linear regression
            - Better at modeling acceleration and volatility
            """)
    
    #   MODEL COMPARISON PAGE 
    elif page == "Model Comparison":
        st.markdown('<h1>Three-Way Model Comparison</h1>', unsafe_allow_html=True)
        st.markdown("---")
        
        # Shared settings
        st.sidebar.header("Comparison Settings")
        top_n = st.sidebar.slider('Number of areas:', 5, 20, 10, key='comp_top_n')
        forecast_years = st.sidebar.slider('Forecast years:', 1, 5, 1, key='comp_years')
        alpha = st.sidebar.slider("Historical Volume Weight:", 0.0, 1.0, 0.95, 0.05, key='comp_alpha')
        
        # Get all three predictions
        with st.spinner('Running all three models...'):
            hist_predictions = predict_historical_risk(df, top_n=top_n, alpha=alpha, beta=1-alpha)
            linreg_predictions = predict_high_risk_areas(df, top_n=top_n, forecast_years=forecast_years)
            try:
                xgb_predictions = predict_xgboost_risk(df, top_n=top_n, forecast_years=forecast_years)
                xgb_available = True
            except ImportError:
                st.warning("XGBoost not available. Install with: pip install xgboost")
                xgb_available = False
        
        # Metrics comparison
        st.subheader("Model Performance Comparison")
        
        if xgb_available:
            col1, col2, col3 = st.columns(3)
        else:
            col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Historical Analysis")
            st.metric("Max Risk", f"{hist_predictions['Predictive_Risk_Score'].max():.1f}")
            st.metric("Avg Risk", f"{hist_predictions['Predictive_Risk_Score'].mean():.1f}")
            increasing_hist = (hist_predictions['Hijack_Trend'] > 0).sum()
            st.metric("Rising Trends", f"{increasing_hist}/{len(hist_predictions)}")
        
        with col2:
            st.markdown("### Linear Regression")
            st.metric("Max Risk", f"{linreg_predictions['Predictive_Risk_Score'].max():.1f}")
            st.metric("Avg Risk", f"{linreg_predictions['Predictive_Risk_Score'].mean():.1f}")
            increasing_lin = (linreg_predictions['Trend_Slope'] > 0).sum()
            st.metric("Rising Trends", f"{increasing_lin}/{len(linreg_predictions)}")
        
        if xgb_available:
            with col3:
                st.markdown("### XGBoost")
                st.metric("Max Risk", f"{xgb_predictions['Predictive_Risk_Score'].max():.1f}")
                st.metric("Avg Risk", f"{xgb_predictions['Predictive_Risk_Score'].mean():.1f}")
                increasing_xgb = (xgb_predictions['Trend_Slope'] > 0).sum()
                st.metric("Rising Trends", f"{increasing_xgb}/{len(xgb_predictions)}")
        
        st.markdown("---")
        
        # Top 10 comparison table
        st.subheader("Top 10 Stations: All Models")
        
        if xgb_available:
            col1, col2, col3 = st.columns(3)
        else:
            col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Historical")
            hist_top10 = hist_predictions.head(10)[['Station', 'Province', 'Predictive_Risk_Score']].copy()
            hist_top10['Rank'] = range(1, len(hist_top10) + 1)
            st.dataframe(hist_top10[['Rank', 'Station', 'Predictive_Risk_Score']].round(2), 
                        use_container_width=True, hide_index=True)
        
        with col2:
            st.markdown("### Linear Regression")
            linreg_top10 = linreg_predictions.head(10)[['Station', 'Province', 'Predictive_Risk_Score']].copy()
            linreg_top10['Rank'] = range(1, len(linreg_top10) + 1)
            st.dataframe(linreg_top10[['Rank', 'Station', 'Predictive_Risk_Score']].round(2), 
                        use_container_width=True, hide_index=True)
        
        if xgb_available:
            with col3:
                st.markdown("### XGBoost")
                xgb_top10 = xgb_predictions.head(10)[['Station', 'Province', 'Predictive_Risk_Score']].copy()
                xgb_top10['Rank'] = range(1, len(xgb_top10) + 1)
                st.dataframe(xgb_top10[['Rank', 'Station', 'Predictive_Risk_Score']].round(2), 
                            use_container_width=True, hide_index=True)
        
        st.markdown("---")
        
        # Agreement analysis
        st.subheader("Model Agreement Analysis")
        
        hist_stations = set(hist_predictions['Station'].head(10))
        linreg_stations = set(linreg_predictions['Station'].head(10))
        
        if xgb_available:
            xgb_stations = set(xgb_predictions['Station'].head(10))
            all_three = hist_stations.intersection(linreg_stations).intersection(xgb_stations)
            any_two = (hist_stations.intersection(linreg_stations).union(
                      hist_stations.intersection(xgb_stations)).union(
                      linreg_stations.intersection(xgb_stations)))
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("All 3 Models Agree", len(all_three))
            with col2:
                st.metric("Any 2 Models Agree", len(any_two))
            with col3:
                agreement_pct = (len(all_three) / 10) * 100
                st.metric("3-Way Agreement %", f"{agreement_pct:.0f}%")
            
            if len(all_three) > 0:
                st.markdown("**Stations in ALL THREE top 10 lists:**")
                for station in all_three:
                    st.write(f"- {station}")
        else:
            overlap = hist_stations.intersection(linreg_stations)
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Both Models Agree", len(overlap))
            with col2:
                agreement_pct = (len(overlap) / 10) * 100
                st.metric("Agreement %", f"{agreement_pct:.0f}%")
            
            if len(overlap) > 0:
                st.markdown("**Stations in BOTH top 10 lists:**")
                for station in overlap:
                    st.write(f"- {station}")
    
    # ========== SIDE-BY-SIDE COMPARISON PAGE (OLD) ==========
    elif page == "Side-by-Side Comparison":
        st.markdown('<h1>Historical vs Predictive Analysis Comparison</h1>', unsafe_allow_html=True)
        st.markdown("---")
        
        # Shared settings
        st.sidebar.header("Comparison Settings")
        top_n = st.sidebar.slider('Number of areas:', 5, 20, 10, key='comp_top_n')
        forecast_years = st.sidebar.slider('Forecast years:', 1, 5, 1, key='comp_years')
        alpha = st.sidebar.slider("Historical Volume Weight:", 0.0, 1.0, 0.95, 0.05, key='comp_alpha')
        
        # Get both predictions
        with st.spinner('Generating both analyses...'):
            hist_predictions = predict_historical_risk(df, top_n=top_n, alpha=alpha, beta=1-alpha)
            pred_predictions = predict_high_risk_areas(df, top_n=top_n, forecast_years=forecast_years)
        
        # Metrics comparison
        st.subheader("Key Metrics Comparison")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Historical Analysis")
            metric1, metric2, metric3 = st.columns(3)
            with metric1:
                st.metric("Max Risk", f"{hist_predictions['Predictive_Risk_Score'].max():.1f}")
            with metric2:
                st.metric("Avg Risk", f"{hist_predictions['Predictive_Risk_Score'].mean():.1f}")
            with metric3:
                increasing_hist = (hist_predictions['Hijack_Trend'] > 0).sum()
                st.metric("Rising", f"{increasing_hist}/{len(hist_predictions)}")
        
        with col2:
            st.markdown("### Predictive Model")
            metric1, metric2, metric3 = st.columns(3)
            with metric1:
                st.metric("Max Risk", f"{pred_predictions['Predictive_Risk_Score'].max():.1f}")
            with metric2:
                st.metric("Avg Risk", f"{pred_predictions['Predictive_Risk_Score'].mean():.1f}")
            with metric3:
                increasing_pred = (pred_predictions['Trend_Slope'] > 0).sum()
                st.metric("Rising", f"{increasing_pred}/{len(pred_predictions)}")
        
        st.markdown("---")
        
        # Province breakdown comparison
        st.subheader("Province Distribution Comparison")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Historical Top Areas")
            hist_prov_counts = hist_predictions['Province'].value_counts()
            fig_hist_pie = px.pie(
                values=hist_prov_counts.values,
                names=hist_prov_counts.index,
                title='Historical Risk by Province'
            )
            st.plotly_chart(fig_hist_pie, use_container_width=True)
        
        with col2:
            st.markdown("### Predicted Top Areas")
            pred_prov_counts = pred_predictions['Province'].value_counts()
            fig_pred_pie = px.pie(
                values=pred_prov_counts.values,
                names=pred_prov_counts.index,
                title='Predicted Risk by Province'
            )
            st.plotly_chart(fig_pred_pie, use_container_width=True)
        
        st.markdown("---")
        
        # Top 10 stations comparison
        st.subheader("Top 10 Stations: Historical vs Predicted")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Historical Top 10")
            hist_top10 = hist_predictions.head(10)[['Station', 'Province', 'Predictive_Risk_Score']].copy()
            hist_top10['Rank'] = range(1, len(hist_top10) + 1)
            st.dataframe(hist_top10[['Rank', 'Station', 'Province', 'Predictive_Risk_Score']].round(2), 
                        use_container_width=True, hide_index=True)
        
        with col2:
            st.markdown("### Predicted Top 10")
            pred_top10 = pred_predictions.head(10)[['Station', 'Province', 'Predictive_Risk_Score']].copy()
            pred_top10['Rank'] = range(1, len(pred_top10) + 1)
            st.dataframe(pred_top10[['Rank', 'Station', 'Province', 'Predictive_Risk_Score']].round(2), 
                        use_container_width=True, hide_index=True)
        
        st.markdown("---")
        
        # Agreement analysis
        st.subheader("Model Agreement Analysis")
        
        hist_stations = set(hist_predictions['Station'].head(10))
        pred_stations = set(pred_predictions['Station'].head(10))
        
        overlap = hist_stations.intersection(pred_stations)
        overlap_pct = (len(overlap) / 10) * 100
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Stations in Both Top 10", len(overlap))
        
        with col2:
            st.metric("Agreement Percentage", f"{overlap_pct:.0f}%")
        
        with col3:
            hist_only = len(hist_stations - pred_stations)
            st.metric("Historical Only", hist_only)
        
        if len(overlap) > 0:
            st.markdown("**Stations appearing in both top 10:**")
            for station in overlap:
                st.write(f"- {station}")

except Exception as e:
    st.error(f"Error: {str(e)}")
    with st.expander("Debug Info"):
        st.code(str(e))
        import traceback
        st.code(traceback.format_exc())