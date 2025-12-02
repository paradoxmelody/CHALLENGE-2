# app.py structure
import streamlit as st
import pandas as pd
import pydeck as pdk
import numpy as np

# Assume this function loads your merged data with 'lat', 'lon', and 'ML_Risk_Score'
@st.cache_data
def load_hotspot_data():
    # Load your combined and predicted location data here
    df = pd.DataFrame({
        'lat': np.random.uniform(-26.3, -25.7, 100),
        'lon': np.random.uniform(27.8, 28.3, 100),
        'ML_Risk_Score': np.random.rand(100), # Your model output (0 to 1)
    })
    return df

data = load_hotspot_data()

# --- Page Navigation in Sidebar ---
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to:", ["Hotspot Map (City Planner)", "Personal Risk Assessment"])

if page == "Hotspot Map (City Planner)":
    st.header(" Gauteng Hijacking Hotspot Map")
    
    # Define the Pydeck Heatmap Layer
    heatmap_layer = pdk.Layer(
        "HeatmapLayer",
        data=data,
        opacity=0.8,
        get_position=['lon', 'lat'], # Pydeck requires [lon, lat]
        get_weight='ML_Risk_Score * 10', # Scale 0-1 score for visualization
        radius_pixels=30,
        color_range=[
            [0, 255, 0],   # Green (Low Risk)
            [255, 255, 0], # Yellow (Moderate Risk)
            [255, 0, 0]    # Red (High Risk)
        ]
    )

    # Initial view centered on Gauteng/JHB
    view_state = pdk.ViewState(latitude=-26.2, longitude=28.0, zoom=9, pitch=0)

    st.pydeck_chart(pdk.Deck(
        map_style="mapbox://styles/mapbox/light-v9",
        initial_view_state=view_state,
        layers=[heatmap_layer],
    ))
    # 

elif page == "Personal Risk Assessment":
    st.header("  Personalized Risk Calculator")
    
    # --- User Input Simulation ---
    vehicle_model = st.selectbox("Vehicle Model:", ["Toyota Hilux", "VW Polo", "Ford Ranger", "Other"])
    vehicle_year = st.slider("Vehicle Year:", 2000, 2025, 2018)
    user_location = st.text_input("Current Location (Street Address):", "Sandton, Johannesburg")
    
    if st.button("Calculate Risk"):
        # 1. Get Location Risk: Geocode user_location to lat/lon (using a geocoding service)
         
        location_risk_score = 0.85 # Placeholder for lookup
        
        # 3. Calculate Vehicle/User Risk (using the teammate's model/logic)
        vehicle_risk = 0.15 # Placeholder
        behavior_risk = 0.05 # Placeholder
        
        # 4. Apply Final Weighted Formula
        final_risk = (0.6 * location_risk_score) + (0.3 * vehicle_risk) + (0.1 * behavior_risk)
        
        st.metric(
            label="Final Personal Hijacking Risk Score",
            value=f"{int(final_risk * 100)}%",
            delta=f"Location Risk: {int(location_risk_score * 100)}%"
        )
        
        st.subheader("Safety Recommendations")
        if final_risk > 0.7:
            st.warning(" High Risk: Avoid traveling between 6 PM and 6 AM, and vary your routes.")
        else:
            st.info(" Moderate Risk: Maintain standard awareness and security protocols.")

# --- End of app.py ---