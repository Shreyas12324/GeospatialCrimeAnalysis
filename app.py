import streamlit as st
import pandas as pd
import plotly.express as px
from streamlit_folium import st_folium
from predict_crime import predict_crime_category_with_score
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet


# Load Dataset
file_path = "crimes_in_india.csv"  
df = pd.read_csv(file_path)

# Data Preprocessing
required_columns = {'Year', 'Group_Name', 'Cases_Property_Stolen'}
if not required_columns.issubset(df.columns):
    raise ValueError(f"Dataset must include the following columns: {required_columns}")

df = df[['Year', 'Group_Name', 'Cases_Property_Stolen']].dropna()
df['Year'] = df['Year'].astype(int)
df['Cases_Property_Stolen'] = pd.to_numeric(df['Cases_Property_Stolen'], errors='coerce')
df['Group_Name'] = df['Group_Name'].str.strip().str.title()

df_agg = df.groupby('Year')['Cases_Property_Stolen'].sum().reset_index()
upper_limit = df_agg['Cases_Property_Stolen'].quantile(0.99)
df_agg = df_agg[df_agg['Cases_Property_Stolen'] <= upper_limit]

# ARIMA Model
arima_order = (1, 1, 1)
arima_model = ARIMA(df_agg['Cases_Property_Stolen'], order=arima_order)
arima_fit = arima_model.fit()
last_year = df_agg['Year'].max()
future_years = list(range(last_year + 1, last_year + 6))
arima_forecast = arima_fit.forecast(steps=5)
arima_pred = pd.Series(arima_forecast.values, index=future_years)

# Prophet Model
df_prophet = df_agg.rename(columns={'Year': 'ds', 'Cases_Property_Stolen': 'y'})
df_prophet['ds'] = pd.to_datetime(df_prophet['ds'], format='%Y')
prophet_model = Prophet()
prophet_model.fit(df_prophet)
future = prophet_model.make_future_dataframe(periods=5, freq='Y')
forecast = prophet_model.predict(future)
prophet_pred = forecast.set_index('ds')['yhat'].tail(5)
prophet_pred.index = prophet_pred.index.year

# Combine ARIMA + Prophet predictions
ensemble_pred = (arima_pred + prophet_pred) / 2



# Set up Streamlit page config 
st.set_page_config(
    page_title="SF Crime Analytics Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS 
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 1.5rem;
        padding-bottom: 1rem;
        border-bottom: 2px solid #E5E7EB;
    }
    .sub-header {
        font-size: 1.8rem;
        color: #1E3A8A;
        margin-top: 1rem;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid #E5E7EB;
    }
    .card {
        padding: 1.5rem;
        border-radius: 0.5rem;
        background-color: #F9FAFB;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #EFF6FF;
        border-left: 4px solid #3B82F6;
    }
    .sidebar .sidebar-content {
        background-color: #F3F4F6;
    }
    .stButton button {
        background-color: #3B82F6;
        color: white;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Load the dataset
@st.cache_data
def load_data():
    return pd.read_csv("clustered_sfpd_2018.csv")

df = load_data()

with st.sidebar:
    st.markdown("## Navigation")
    st.markdown("---")
    page = st.radio("Select Page", ["Overview", "Cluster Map", "Crime Scatterplot", "Top Crimes", "Crime Forecasting"], label_visibility="collapsed")

    st.markdown("---")
    st.markdown("### Quick Stats")
    total_incidents = len(df)
    total_districts = len(df['PdDistrict'].unique())
    total_categories = len(df['Category'].unique())
    
    st.markdown(f"**Total Incidents:** {total_incidents:,}")
    st.markdown(f"**Districts:** {total_districts}")
    st.markdown(f"**Crime Categories:** {total_categories}")

    st.markdown("---")
    with st.expander("🧠 Crime Category Predictor"):
        st.subheader("Predict Likely Crime")

        day = st.selectbox("Day of the Week", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
        hour = st.slider("Hour of Day (0-23)", 0, 23, 12)
        district = st.selectbox("Police District", ["TARAVAL", "SOUTHERN", "INGLESIDE", "NORTHERN", "BAYVIEW", "CENTRAL", "RICHMOND", "MISSION", "PARK"])

        if st.button("Predict Crime"):
            prediction, scores = predict_crime_category_with_score(day, hour, district)
            st.success(f"🔎 Predicted Crime Category: {prediction}")

            # Top scores display
            top_scores = {cat: score for cat, score in scores.items() if score > 0}
            top_scores = dict(sorted(top_scores.items(), key=lambda x: x[1], reverse=True)[:5])

            st.subheader("📊 Top Prediction Scores")
            for cat, score in top_scores.items():
                st.write(f"{cat}: {score:.3f}")

# Overview, Cluster Map, Crime Scatterplot, Top Crimes Sections
#for later 
if page == "Overview":
    #  existing overview code
    pass
elif page == "Cluster Map":
    #  existing cluster map code
    pass
elif page == "Crime Scatterplot":
    #  existing crime scatterplot code
    pass
elif page == "Top Crimes":
    #    existing top crimes code
    pass

# Crime Forecasting Section
elif page == "Crime Forecasting":
    st.title("Crime Forecasting")
    st.markdown("This section shows predictions for the next 5 years of property crimes.")

    # Add a button to display the forecasted data
    if st.button("Show Crime Forecast"):
        st.subheader("Crime Forecast for the Next 5 Years")

        # Plotting the data
        plt.figure(figsize=(12, 6))
        plt.plot(df_agg['Year'], df_agg['Cases_Property_Stolen'], marker='o', label='Historical Data')
        plt.plot(arima_pred.index, arima_pred, marker='x', linestyle='--', label='ARIMA Forecast')
        plt.plot(prophet_pred.index, prophet_pred, marker='s', linestyle='--', label='Prophet Forecast')
        plt.plot(ensemble_pred.index, ensemble_pred, marker='d', linestyle='--', label='Ensemble Forecast')
        
        plt.xlabel("Year")
        plt.ylabel("Cases of Property Stolen")
        plt.title("Crime Forecasting Using ARIMA and Prophet Models")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        st.pyplot(plt)  # Streamlit-specific way to display matplotlib plots
        
        st.markdown("### ARIMA Forecast")
        st.write(arima_pred)

        st.markdown("### Prophet Forecast")
        st.write(prophet_pred)

        st.markdown("### Ensemble Forecast (ARIMA + Prophet)")
        st.write(ensemble_pred)





# App header
st.markdown("<h1 class='main-header'>Crime Analytics Dashboard</h1>", unsafe_allow_html=True)

# ---- OVERVIEW ----
if page == "Overview":
    st.markdown("<h2 class='sub-header'>Overview</h2>", unsafe_allow_html=True)
    
    # Basic metrics in a row
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("<div class='card metric-card'>", unsafe_allow_html=True)
        st.metric(label="Total Incidents", value=f"{len(df):,}")
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col2:
        st.markdown("<div class='card metric-card'>", unsafe_allow_html=True)
        st.metric(label="Districts", value=len(df['PdDistrict'].unique()))
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col3:
        st.markdown("<div class='card metric-card'>", unsafe_allow_html=True)
        st.metric(label="Crime Categories", value=len(df['Category'].unique()))
        st.markdown("</div>", unsafe_allow_html=True)
    
    # Dataset preview in a card
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<h3>Dataset Preview</h3>", unsafe_allow_html=True)
    st.dataframe(df.head(10), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Distribution of crimes by district (bar chart)
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<h3>Crime Distribution by District</h3>", unsafe_allow_html=True)
    
    district_counts = df['PdDistrict'].value_counts().reset_index()
    district_counts.columns = ['District', 'Count']
    
    fig = px.bar(
        district_counts, 
        x='District', 
        y='Count',
        color='Count',
        color_continuous_scale='Blues',
        labels={'Count': 'Number of Incidents'},
        title=''
    )
    fig.update_layout(xaxis_title="District", yaxis_title="Number of Incidents")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ---- CLUSTER MAP ----
elif page == "Cluster Map":
    st.markdown("<h2 class='sub-header'>Clustered Crime Map</h2>", unsafe_allow_html=True)
    
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("""
    This interactive map shows clustered crime data in San Francisco. The map includes:
    - Crime hotspots as a heatmap overlay
    - Cluster markers showing the number of incidents
    - Tooltips with detailed information on hover
    """)
    
    # Load and render pre-generated HTML map
    with open("clustered_crime_map_with_tooltips_and_heatmap.html", 'r', encoding='utf-8') as f:
        html_map = f.read()
        st.components.v1.html(html_map, height=700)
    st.markdown("</div>", unsafe_allow_html=True)

# ---- CRIME SCATTERPLOT ----
elif page == "Crime Scatterplot":
    st.markdown("<h2 class='sub-header'>Crime Location Analysis</h2>", unsafe_allow_html=True)
    
    # Filters in a card
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        district = st.selectbox("Select District", sorted(df['PdDistrict'].dropna().unique()))
    
    with col2:
        category = st.selectbox("Select Crime Category", sorted(df['Category'].dropna().unique()))
    
    filtered_df = df[(df['PdDistrict'] == district) & (df['Category'] == category)]
    
    st.markdown(f"**Displaying {len(filtered_df):,} incidents in {district} for {category} crimes**")
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Check if filtered data is empty
    if filtered_df.empty:
        st.warning(f"No data found for {category} crimes in {district}. Please try different filters.")
    else:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        # Create a better looking scatter plot with Plotly
        fig = px.scatter(
            filtered_df, 
            x='X', 
            y='Y',
            color_discrete_sequence=['#3B82F6'],
            opacity=0.7,
            title=f"Crime Locations in {district} ({category})"
        )
        fig.update_traces(marker=dict(size=6, line=dict(width=1, color='white')))

        fig.update_layout(
            xaxis_title="Longitude",
            yaxis_title="Latitude",
            plot_bgcolor='rgba(240, 249, 255, 0.8)',
            margin=dict(l=20, r=20, t=40, b=20)
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Add a histogram of time of day if timestamp is available
        if 'Time' in filtered_df.columns:
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.markdown("<h3>Time Distribution</h3>", unsafe_allow_html=True)
            
            try:
                # If Time column exists and can be converted to datetime
                time_data = pd.to_datetime(filtered_df['Time'], errors='coerce')
                time_data = time_data.dropna()
                
                if not time_data.empty:
                    hours = time_data.dt.hour
                    
                    # Create a DataFrame for the histogram to avoid label issues
                    hours_df = pd.DataFrame({'Hour': hours})
                    
                    fig = px.histogram(
                        hours_df,
                        x='Hour',  # Use the column name instead of raw data
                        nbins=24,
                        range_x=[0, 24],
                        color_discrete_sequence=['#3B82F6'],
                        title=f"Time Distribution of {category} in {district}"
                    )
                    fig.update_layout(
                        xaxis_title="Hour of Day (24-hour format)",
                        yaxis_title="Number of Incidents",
                        plot_bgcolor='rgba(240, 249, 255, 0.8)',
                        margin=dict(l=20, r=20, t=40, b=20)
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No valid time data available for the selected crimes.")
            except:
                st.info("Time analysis not available for this dataset.")
            
            st.markdown("</div>", unsafe_allow_html=True)

# ---- TOP CRIMES ----
elif page == "Top Crimes":
    st.markdown("<h2 class='sub-header'>Top Crime Categories</h2>", unsafe_allow_html=True)
    
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    # Get top crimes
    top_n = st.slider("Number of top crimes to display", min_value=5, max_value=20, value=10)
    top_crimes = df['Category'].value_counts().head(top_n)
    
    # Convert Series to DataFrame for better label handling
    crimes_df = top_crimes.reset_index()
    crimes_df.columns = ['Category', 'Count']  # Give proper column names
    
    fig = px.bar(
        crimes_df,
        x='Category',
        y='Count',
        color='Count',
        color_continuous_scale='Blues',
        title=f"Top {top_n} Crime Categories in San Francisco (2018)"
    )
    fig.update_layout(
        xaxis_title="Crime Category",
        yaxis_title="Number of Incidents",
        xaxis_tickangle=-45,
        plot_bgcolor='rgba(240, 249, 255, 0.8)',
        margin=dict(l=20, r=20, t=40, b=40)
    )
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Add a pie chart for comparison
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<h3>Proportional Distribution</h3>", unsafe_allow_html=True)
    
    # Use the DataFrame for the pie chart too
    fig = px.pie(
        crimes_df,
        values='Count',
        names='Category',
        title=f"Proportion of Top {top_n} Crime Categories",
        color_discrete_sequence=px.colors.sequential.Blues_r
    )
    fig.update_traces(textposition='inside', textinfo='percent+label')
    fig.update_layout(
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5)
    )
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("<p style='text-align: center; color: #6B7280; font-size: 0.8rem;'>San Francisco Crime Data Analytics Dashboard • 2018 Data</p>", unsafe_allow_html=True)