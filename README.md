# Crime Analytics Dashboard

A Streamlit-based web application for analyzing and predicting crime patterns using San Francisco Police Department data.

## Features

- Interactive crime cluster visualization on maps
- Crime category prediction using machine learning
- Time series forecasting with ARIMA and Prophet models
- District-wise crime analysis
- Crime trend visualization

## Requirements

- Python 3.8+
- pandas
- numpy
- streamlit
- streamlit-folium
- plotly
- matplotlib
- scikit-learn
- statsmodels
- prophet
- joblib
- folium

## Installation

1. Clone the repository
2. Install dependencies:
   ```
   pip install pandas numpy streamlit streamlit-folium plotly matplotlib scikit-learn statsmodels prophet joblib folium
   ```

## Usage

Run the Streamlit application:

```
streamlit run app.py
```

## Project Structure

- `app.py` - Main Streamlit dashboard application
- `predict_crime.py` - Crime category prediction module
- `train_predictor.py` - Model training script
- `preprocess.py` - Data preprocessing utilities
- `cluster_crimes.py` - Crime clustering analysis
- `map_clusters.py` - Map visualization for clusters
- `crime_trend.py` - Crime trend analysis

## Data Files

- `sfpd_2018.csv` - Raw SFPD crime data
- `cleaned_sfpd_2018.csv` - Preprocessed crime data
- `clustered_sfpd_2018.csv` - Crime data with cluster labels
- `crimes_in_india.csv` - India crime statistics for forecasting

## Model Files

- `predictor_model.pkl` - Trained crime prediction model
- `le_category.pkl` - Label encoder for crime categories
- `le_day.pkl` - Label encoder for days of week
- `le_district.pkl` - Label encoder for police districts

## License

This project is for educational purposes.
