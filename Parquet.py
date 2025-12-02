import streamlit as st
import pandas as pd
import pydeck as pdk
import numpy as np

# Set the page configuration
st.set_page_config(
    page_title="Gauteng Hijacking Risk Dashboard",
    layout="wide"
)

# --- 0. The Personal Risk Model: Given Global Citizenship ---
# This function must dwell in the global realm, outside of any cached calls.
# It holds the precious logic from the other team member, assessing risk factors
# related to the vehicle and the owner's habits.
def calculate_personal_risk(vehicle_type, price, behavior_score):
    """
    Simulates the personal risk model logic (e.g., XGBoost prediction for vehicle type).
    Returns a score between 0.0 and 1.0.
    """
    base_risk = 0.5 # The neutral starting point
    
    # These factors gently nudge the risk dial based on vehicle/behavior archetypes
    if vehicle_type == "Toyota Hilux": base_risk += 0.2
    if price >= 500000: base_risk += 0.1
    if behavior_score == "Street Parking": base_risk += 0.15
    
    return min(base_risk, 1.0) 


# --- 1. Load Data: The Cache Keeper ---
# The '@st.cache_data' decorator acts as a tireless historian, remembering the heavy 
# DataFrame and only reloading it if the source file changes.
@st.cache_data
def load_data():
    """Loads and preprocesses the geospatial data (Hotspot Map data)."""
    # Fetching the rich CSV treasure provided by your teammate
    df = pd.read_csv('Processed_Map_Data.csv')
    
    # Casting a single, necessary magic spell to ensure the 'suburb' column is clean
    df['suburb'] = df['suburb'].astype(str).str.strip() 
    
    # We return only the massive data table, letting the function logic live outside!
    return df 

# The data is called forth from the cache, ready to paint the map!
data = load_data() 


# --- 2. Page Navigation ---
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to:", ["Hotspot Map (City Planner)", "Personal Risk Assessment"])

#Hotspot 
if page == "Hotspot Map (City Planner)":
    st.header(" Gauteng Hijacking Hotspot Map (City Planner View)")
    
    

# Personal Risk Assessment
elif page == "Personal Risk Assessment":
    st.header(" Personalized Risk Calculator (Vehicle Owner View)")
    
    # ... (User Input Fields logic remains the same) ...
    
    if st.button("Calculate My Final Risk Score"):
        
        # 1. Get Location Risk (A simple lookup into the Hotspot's wisdom)
        user_location_suburb = st.session_state.get('suburb_selection', data['suburb'].unique()[0]) # Use a reliable default
        loc_risk_df = data[data['suburb'] == user_location_suburb]
        
        if not loc_risk_df.empty:
            location_risk_score = loc_risk_df['ML_Hotspot_Score'].mean()
        else:
             # If the suburb is an uncharted territory
             location_risk_score = 0.5 
        
        # 2. Get Personal Model Score (Calling the globally-freed risk function!)
        personal_model_score = calculate_personal_risk(vehicle_model, vehicle_price, user_behavior)

        # 3. Apply Final Weighted Formula (The Grand Unification of Scores)
        final_risk = (location_risk_score * 0.6) + (personal_model_score * 0.4)
        
        # ... (Display Results logic remains the same) ...