# EV Charging Station Usage Modelling for Infrastructure Placement

A data-driven machine learning project that analyses Electric Vehicle (EV) charging station usage, forecasts charging demand, and identifies potential locations for expanding EV charging infrastructure.

## Project Overview

With the increasing adoption of electric vehicles, efficient placement of public charging stations has become an important challenge. This project uses historical EV charging session data to understand charging behaviour, predict future energy demand, analyse station utilisation, and recommend suitable locations for additional charging infrastructure.

The project combines Exploratory Data Analysis (EDA), Machine Learning, Time-Series Forecasting, K-Means Clustering, and location-based analysis to support data-driven infrastructure planning.

## Objectives

- Analyse EV charging session patterns and energy consumption.
- Identify peak charging hours and weekly demand trends.
- Evaluate charging station utilisation and performance.
- Group charging stations based on usage behaviour.
- Forecast hourly EV charging energy demand.
- Rank existing stations based on infrastructure requirements.
- Identify potential locations for new charging stations.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Data Visualization | Matplotlib |
| Clustering | K-Means |
| Forecasting | Seasonal Naive, Linear Regression, Random Forest |
| Development Environment | Jupyter Notebook, VS Code |

## Project Workflow

1. **Data Collection:** Obtain historical EV charging session records.
2. **Data Preprocessing:** Handle missing values, duplicate records, invalid timestamps, and outliers.
3. **Feature Engineering:** Extract charging duration, hour, weekday, month, weekend indicators, and historical demand features.
4. **Exploratory Data Analysis:** Study charging patterns, energy consumption, and station utilisation.
5. **Station Clustering:** Apply K-Means to identify groups of stations with similar usage characteristics.
6. **Demand Forecasting:** Train and evaluate multiple forecasting models.
7. **Infrastructure Placement:** Calculate station priority scores and identify potential expansion locations.

## Machine Learning Models

The project evaluates three forecasting approaches:

### 1. Seasonal Naive
Uses historical demand from the same hour in the previous week as a baseline prediction.

### 2. Linear Regression
Models relationships between historical demand, time-based features, and energy consumption.

### 3. Random Forest Regressor
Uses an ensemble of decision trees to capture nonlinear relationships and improve forecasting performance.

### Evaluation Metrics

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

## Station Clustering

K-Means clustering is used to group charging stations based on features such as:

- Sessions per day
- Average energy consumption
- Average charging duration
- Station utilisation
- Evening peak demand

The Silhouette Score is used to assess clustering quality.

## Infrastructure Placement Strategy

The project uses a multi-criteria placement score to rank existing charging stations.

The score considers:

- Daily charging sessions
- Station utilisation
- Evening peak demand

It also uses demand-weighted K-Means clustering to identify potential locations for new charging infrastructure.

This approach helps identify high-demand areas where additional charging capacity may be beneficial.

## Project Structure

```text
EV_Charging/
│
├── ev_analysis.py
├── README.md
├── requirements.txt
│
├── cand.csv
├── profile.csv
├── stations.csv
├── summary.json
├── top.csv
│
├── fig_dist.png
├── fig_fc.png
├── fig_heat.png
├── fig_imp.png
├── fig_map.png
├── fig_place.png
├── fig_sil.png
└── fig_temporal.png
```

*The CSV and PNG files contain generated analysis results and visualizations.*

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Gnanaprakash1609/EV_Charging.git
```

### 2. Navigate to the Project Directory

```bash
cd EV_Charging
```

### 3. Create a Virtual Environment (Optional)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Project

```bash
python ev_analysis.py
```

Make sure the required input dataset is available at the location expected by the Python script.

## Expected Outputs

The project generates analysis results and visualizations, including:

- Charging demand distribution.
- Temporal charging patterns.
- Charging station geographical distribution.
- Station clustering and Silhouette Score.
- Feature importance analysis.
- Actual versus predicted demand.
- Station priority rankings.
- Candidate locations for infrastructure expansion.

## Applications

- EV charging infrastructure planning.
- Public charging station expansion.
- Charging demand forecasting.
- Station utilisation analysis.
- Data-driven infrastructure investment decisions.
- Smart city and sustainable transportation planning.

## Future Enhancements

- Integrate real-time EV charging station data.
- Implement advanced forecasting models such as XGBoost and LSTM.
- Incorporate road networks, traffic density, and population data.
- Develop an interactive dashboard for infrastructure planners.
- Introduce optimisation algorithms for cost-effective station placement.
- Integrate renewable energy and smart-grid considerations.

## Author

**K. Gnanaprakash**

Information Technology  
Indian Institute of Information Technology, Sonepat

## Repository

GitHub: https://github.com/Gnanaprakash1609/EV_Charging

---

**Note:** Forecasting and placement results should be regenerated using the actual dataset before being treated as real-world findings. Model performance depends on the input data and evaluation configuration.
