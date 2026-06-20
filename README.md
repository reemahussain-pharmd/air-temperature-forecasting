# Air Temperature Time Series Forecasting
**Project Ref:** PRAICP-1003-AirTempTS · DataMites AI Capstone  
**Domain:** Time Series Analysis · Statistical Forecasting · Deep Learning  
**Models:** ARIMA · SARIMA · LSTM

---

## Project Summary

Built a complete time series forecasting pipeline to predict **monthly mean air temperatures** using both classical statistical models (ARIMA, SARIMA) and deep learning (LSTM). The pipeline includes stationarity testing, seasonal decomposition, automatic parameter selection, and a 12-month future forecast.

This project demonstrates the full time series workflow — from data diagnostics through model comparison — and shows when statistical models are competitive with deep learning on short univariate sequences.

---

## Results (12-Month Test Set)

| Model | MAE | RMSE | MAPE | R² |
|---|---|---|---|---|
| ARIMA (5,1,1) | 0.6376 | 0.7528 | 2.24% | −0.2002 |
| SARIMA (1,0,1)(2,1,0,12) | 0.4741 | 0.5326 | 1.68% | 0.3993 |
| **LSTM** | **0.4408** | **0.5265** | **1.56%** | **0.4131** |

**Best model: LSTM** — lowest error on all four metrics.  
**SARIMA is competitive** and provides confidence intervals — essential for planning decisions.

> LSTM MAPE of **1.56%** means average monthly forecast error of just **1.56%** of the actual temperature value.

---

## Dataset

- **Source:** Surface Air Temperature Monthly Mean (DataMites)
- **File:** `surface-air-temperature-monthly-mean.csv`
- **Date range:** January 1982 → June 2020
- **Total observations:** 462 monthly data points
- **No missing values**

```
       Mean_temp
count    462.000
mean      27.665°
std        0.808°
min       25.400°
max       29.500°
```

---

## Why ARIMA Underperformed

ARIMA (pure non-seasonal) scored **R² = −0.2** — worse than a naive baseline. This is expected: temperature data has **strong 12-month seasonality** that ARIMA ignores. SARIMA explicitly models this cycle and delivers R² = 0.40.

```
ARIMA(5,1,1)        — no seasonal component          → MAPE 2.24%
SARIMA(1,0,1)(2,1,0)[12] — seasonal differencing m=12 → MAPE 1.68%
LSTM (64+32 units)  — learns pattern from sequences  → MAPE 1.56%
```

---

## Pipeline

```
Raw CSV (462 monthly temperatures, 1982–2020)
     ↓
EDA — trend plot · monthly boxplot · year×month heatmap · yearly average
     ↓
Seasonal Decomposition (additive + multiplicative, period=12)
     ↓
ADF Stationarity Test → p=0.0005 → ALREADY STATIONARY ✓
     ↓
ACF / PACF Analysis → confirms seasonality at lag 12
     ↓
┌──────────────────┬─────────────────────┬────────────────────────┐
│   Auto-ARIMA     │    Auto-SARIMA       │        LSTM            │
│ (pmdarima, AIC)  │ (pmdarima, m=12, AIC)│ (MinMaxScaler +        │
│ → (5,1,1)        │ → (1,0,1)(2,1,0,12) │  sliding window n=12)  │
└──────────────────┴─────────────────────┴────────────────────────┘
     ↓
Model Comparison (MAE · RMSE · MAPE · R²)
     ↓
Future 12-Month Forecast (SARIMA + 95% CI)
```

---

## Model Details

### ARIMA — Auto-Selected Order: (5, 1, 1)
- **Auto-ARIMA** tested 27 candidate models by AIC
- Best AIC = 700.5 at ARIMA(5,1,1)
- d=1 (one difference applied for stationarity)

### SARIMA — Auto-Selected Order: (1, 0, 1) × (2, 1, 0)[12]
- Tested 44 candidate SARIMA configurations
- Best AIC = 595.97 — lower than all ARIMA candidates
- Seasonal order: D=1 (seasonal differencing), P=2 seasonal AR terms, m=12
- Provides **95% confidence intervals** for each forecast point

### LSTM Architecture
```
Input: 12-month sliding window → shape (samples, 12, 1)
│
├── LSTM(64 units, return_sequences=True) + Dropout(0.2)
├── LSTM(32 units, return_sequences=False) + Dropout(0.2)
├── Dense(16, ReLU)
└── Dense(1)   → next month's temperature (scaled)
     ↓
MinMaxScaler.inverse_transform() → actual temperature value

Total parameters: 29,857 | shuffle=False (critical for time series!)
```

---

## Stationarity Analysis

```
ADF Test on Original Series:
  ADF Statistic : -4.265
  p-value       : 0.0005
  ✅ STATIONARY — no differencing required for ARIMA
```

The series is stationary at the 1% significance level. Annual seasonality is present but does not change the mean over time — reflected in SARIMA's seasonal order D=1.

---

## Key Engineering Decisions

| Decision | Why |
|---|---|
| `shuffle=False` in LSTM | Time order must be preserved — shuffling would leak future data into training |
| MinMaxScaler for LSTM | LSTM gradients destabilize on raw temperature values (~27°) |
| n_steps=12 for LSTM window | Captures one full seasonal cycle as context |
| Auto-ARIMA / Auto-SARIMA | Removes manual guesswork from p,d,q selection |
| EarlyStopping patience=20 | Long patience for LSTM on small datasets to avoid premature stopping |
| SARIMA for future forecast | Provides confidence intervals — critical for real-world planning |

---

## 12-Month Future Forecast (SARIMA, Jul 2020 – Jun 2021)

| Month | Forecast | 95% CI Lower | 95% CI Upper |
|---|---|---|---|
| Jul 2020 | 28.55° | 27.63° | 29.47° |
| Dec 2020 | 26.99° | 25.88° | 28.09° |
| Mar 2021 | 28.41° | 27.29° | 29.53° |
| Jun 2021 | 28.27° | 27.15° | 29.39° |

Seasonal pattern preserved: temperatures dip in Nov–Dec and peak in Apr–May, consistent with 38 years of historical pattern.

---

## Technologies

`Python` · `statsmodels 0.14` · `pmdarima 2.1` · `TensorFlow 2.20` · `Keras 3.x` · `scikit-learn` · `Pandas` · `NumPy` · `Matplotlib` · `Seaborn`

---

## Saved Outputs

| File | Description |
|---|---|
| `PRAICP_1003_AirTemperatureForecasting.ipynb` | Full pipeline notebook |
| `decomposition.png` | Additive + multiplicative decomposition |
| `acf_pacf.png` | ACF/PACF plots for parameter selection |
| `arima_forecast.png` | ARIMA vs actual test period |
| `sarima_forecast.png` | SARIMA + 95% CI vs actual |
| `lstm_forecast.png` | LSTM vs actual + training loss curves |
| `model_comparison.png` | 4-metric bar chart comparison |
| `future_forecast.png` | 12-month forward projection with CI |

---

## Future Improvements

| Enhancement | Expected Gain |
|---|---|
| SARIMAX with exogenous variables (humidity, CO₂) | Capture external drivers |
| Prophet (Meta) | Automatic holiday handling, missing data robustness |
| Transformer / Temporal Fusion Network | State-of-the-art for long sequences |
| Ensemble (SARIMA + LSTM average) | More robust than either model alone |

---

*Project completed as part of the DataMites AI Capstone Programme.*  
*Author: Reema Hussain Mohamed Sulthan · PharmD · AI Expert (IABAC)*
