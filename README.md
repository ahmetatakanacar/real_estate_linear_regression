Real Estate Price Prediction (Linear Regression)

This project predicts **house prices per unit area** using the *Real Estate Valuation* dataset.

Dataset: https://www.kaggle.com/datasets/quantbruce/real-estate-price-prediction

---

##Steps
- Data cleaning & correlation analysis  
- Visualization (heatmap, scatter plots)  
- Feature scaling with `StandardScaler`  
- Model training using `LinearRegression`  
- Evaluation with **MAE, MSE, and R²**

---

##Results
| Metric | Value |
|---------|--------|
| **MAE** | 5.35 |
| **MSE** | 54.58 |
| **R²** | 0.67 |

---

##Key Plots
| Correlation Heatmap | Price vs MRT Distance |
|----------------------|----------------------|
| ![](figures/heatmap.png) | ![](figures/price_vs_mrt.png) |

| Price vs Stores | True vs Predicted |
|-----------------|------------------|
| ![](figures/price_vs_stores.png) | ![](figures/true_vs_predicted.png) |

| Residuals Histogram |
|---------------------|
| ![](figures/residuals_hist.png) |

---

##Tools
Python • Pandas • NumPy • Matplotlib • Seaborn • scikit-learn  

---
