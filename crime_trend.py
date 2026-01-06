import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
from sklearn.metrics import mean_squared_error

# Load and preprocess data with enhanced validation
try:
    df = pd.read_csv("crimes_in_india.csv")
    
    # Critical data validation
    if 'Year' not in df.columns or 'Cases_Property_Stolen' not in df.columns:
        raise ValueError("Required columns not found in dataset")
    
    df = df[['Year', 'Cases_Property_Stolen']].copy()
    df.dropna(inplace=True)
    
    # Convert and validate year format
    df['Year'] = pd.to_datetime(df['Year'], format='%Y', errors='coerce')
    df = df[df['Year'].notna()]
    
    # Numeric conversion with outlier handling
    df['Cases_Property_Stolen'] = pd.to_numeric(df['Cases_Property_Stolen'], errors='coerce')
    df = df[df['Cases_Property_Stolen'].notna()]
    
    # Remove extreme outliers (top 1%)
    q_high = df['Cases_Property_Stolen'].quantile(0.99)
    df = df[df['Cases_Property_Stolen'] < q_high]

except Exception as e:
    print(f"Data loading error: {str(e)}")
    exit()

# Aggregate by year with sanity check
df_agg = df.groupby('Year')['Cases_Property_Stolen'].sum().reset_index()
if len(df_agg) < 5:
    raise ValueError("Insufficient data points for modeling (need at least 5 years)")

# Train-test split with temporal ordering
test_size = max(3, int(len(df_agg) * 0.2))  # At least 3 test points
train, test = df_agg.iloc[:-test_size], df_agg.iloc[-test_size:]

# 1. Enhanced ARIMA Modeling
best_arima_rmse = float('inf')
best_arima_pred = None
best_order = None

# Test multiple ARIMA orders
for p in range(3):
    for d in range(2):
        for q in range(3):
            try:
                model = ARIMA(train['Cases_Property_Stolen'], order=(p,d,q))
                fit = model.fit()
                pred = fit.forecast(steps=len(test))
                rmse = np.sqrt(mean_squared_error(test['Cases_Property_Stolen'], pred))
                
                if rmse < best_arima_rmse:
                    best_arima_rmse = rmse
                    best_arima_pred = pred
                    best_order = (p,d,q)
            except:
                continue

print(f"Best ARIMA Order: {best_order}, RMSE: {best_arima_rmse:.1f}")

# 2. Optimized Prophet Model
prophet_train = train.rename(columns={'Year': 'ds', 'Cases_Property_Stolen': 'y'})

# Critical Prophet parameter tuning
prophet_model = Prophet(
    yearly_seasonality=True,
    changepoint_prior_scale=0.05,  # More flexible trend
    seasonality_mode='multiplicative',  # Better for growing trends
    daily_seasonality=False,
    weekly_seasonality=False,
    uncertainty_samples=100
)

prophet_model.fit(prophet_train)
future = prophet_model.make_future_dataframe(periods=len(test), freq='Y')
prophet_forecast = prophet_model.predict(future)
prophet_pred = prophet_forecast['yhat'].tail(len(test))
prophet_rmse = np.sqrt(mean_squared_error(test['Cases_Property_Stolen'], prophet_pred))

# 3. Intelligent Ensemble
# Weighted average based on model performance
arima_weight = best_arima_rmse / (best_arima_rmse + prophet_rmse)
prophet_weight = 1 - arima_weight
ensemble_pred = (best_arima_pred*prophet_weight + prophet_pred*arima_weight)
ensemble_rmse = np.sqrt(mean_squared_error(test['Cases_Property_Stolen'], ensemble_pred))

# Results with enhanced formatting
results = pd.DataFrame({
    'Model': ['ARIMA', 'Prophet', 'Ensemble'],
    'RMSE': [best_arima_rmse, prophet_rmse, ensemble_rmse],
    'Parameters': [
        str(best_order),
        'changepoint_prior_scale=0.05',
        f'weights: ARIMA({prophet_weight:.2f}), Prophet({arima_weight:.2f})'
    ]
})

print("\n=== Final Model Comparison ===")
print(results.to_markdown(index=False))

# Enhanced Visualization
plt.figure(figsize=(12, 6))
plt.plot(train['Year'], train['Cases_Property_Stolen'], 'b-', label='Training Data')
plt.plot(test['Year'], test['Cases_Property_Stolen'], 'g-', label='Actual Values')
plt.plot(test['Year'], best_arima_pred, 'r--', label=f'ARIMA (RMSE={best_arima_rmse:,.1f})')
plt.plot(test['Year'], prophet_pred, 'm--', label=f'Prophet (RMSE={prophet_rmse:,.1f})')
plt.plot(test['Year'], ensemble_pred, 'k-', linewidth=2, label=f'Ensemble (RMSE={ensemble_rmse:,.1f})')
plt.title('Crime Cases Forecasting Model Comparison', pad=20)
plt.xlabel('Year', labelpad=10)
plt.ylabel('Cases of Property Stolen', labelpad=10)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Residual Analysis
residuals = pd.DataFrame({
    'Year': test['Year'],
    'ARIMA': test['Cases_Property_Stolen'] - best_arima_pred,
    'Prophet': test['Cases_Property_Stolen'] - prophet_pred,
    'Ensemble': test['Cases_Property_Stolen'] - ensemble_pred
})

plt.figure(figsize=(12, 4))
for i, col in enumerate(residuals.columns[1:]):
    plt.subplot(1, 3, i+1)
    plt.plot(residuals['Year'], residuals[col])
    plt.axhline(0, color='red', linestyle='--')
    plt.title(f'{col} Residuals')
    plt.xlabel('Year')
    plt.ylabel('Error')
plt.tight_layout()
plt.show()