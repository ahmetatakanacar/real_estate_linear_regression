# Real Estate Price Prediction (Linear Regression)

Predicting **house price per unit area** using the *Real Estate Valuation* dataset.  
Dataset: https://www.kaggle.com/datasets/quantbruce/real-estate-price-prediction

## Steps
- Data cleaning & correlation analysis
- Visualization (heatmap, scatter plots)
- Feature scaling with `StandardScaler`
- Model training: `LinearRegression`
- Evaluation: **MAE, MSE, R²**

## Results
| Metric | Value |
|-------:|:-----|
| MAE    | 5.35 |
| MSE    | 54.58 |
| R²     | 0.67 |

## Key Plots
![](figures/correlation_heatmap.png)
![](figures/price_vs_mrt.png)
![](figures/price_vs_stores.png)
![](figures/true_vs_pred.png)
![](figures/residuals_hist.png)
