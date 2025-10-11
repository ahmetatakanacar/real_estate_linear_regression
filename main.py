import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("real_estate.csv")

print(df.head())
print(df.isnull().sum())
print(df.describe())

df.drop(["No","X1 transaction date"],axis = 1,inplace = True)
print(df.corr())

corr = df.corr(numeric_only = True)
plt.figure(figsize = (10,6))
sns.heatmap(corr,annot = True)
plt.title("Correlation Heatmap")
plt.show()

plt.scatter(df["X3 distance to the nearest MRT station"],df["Y house price of unit area"])
plt.title("Price vs MRT Distance")
plt.show()

plt.scatter(df["X4 number of convenience stores"],df["Y house price of unit area"],alpha = 0.7)
plt.xlabel("Convenience Stores")
plt.ylabel("Price per unit area")
plt.title("Price vs Stores")
plt.show()

data = [
      "X2 house age",
      "X3 distance to the nearest MRT station",
      "X4 number of convenience stores",
      "X5 latitude",
      "X6 longitude"
]
X = df[data]
y = df["Y house price of unit area"]

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size = 0.2,random_state = 42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

linear = LinearRegression()
linear.fit(X_train_scaled,y_train)
print("Coefficient: ",linear.coef_)
print("Intercept: ",linear.intercept_)

y_pred = linear.predict(X_test_scaled)
print("y_pred: ",y_pred)
residuals = y_test - y_pred
print(residuals)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
score = r2_score(y_test, y_pred)
print(f"Mean Absolute Error: {mae:.2f}")
print(f"Mean Squared Error: {mse:.2f}")
print(f"R2 Score: {score:.2f}")

plt.scatter(y_test, y_pred, alpha=0.7)
min_v = np.minimum(y_test.min(), y_pred.min())
max_v = np.maximum(y_test.max(), y_pred.max())
plt.plot([min_v, max_v],[min_v, max_v],color = "r")
plt.xlabel("True Price")
plt.ylabel("Predicted Price")
plt.title("True vs Predicted")
plt.tight_layout()
plt.show()

plt.figure()
plt.hist(residuals, bins=30)
plt.title("(y_true - y_pred)")
plt.xlabel("Residual")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

