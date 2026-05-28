import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

# Load dataset
data = pd.read_csv("housing.csv")

# Features
X = data[['area', 'bedrooms', 'bathrooms', 'stories', 'parking']]

# Target
y = data['price']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ---------------- Linear Regression ---------------- #

lr_model = LinearRegression()

lr_model.fit(X_train, y_train)

# ---------------- Random Forest ---------------- #

rf_model = RandomForestRegressor()

rf_model.fit(X_train, y_train)

# ---------------- XGBoost ---------------- #

xgb_model = XGBRegressor()

xgb_model.fit(X_train, y_train)

# ---------------- Save Models ---------------- #

pickle.dump(lr_model, open("model.pkl", "wb"))

pickle.dump(rf_model, open("rf_model.pkl", "wb"))

pickle.dump(xgb_model, open("xgb_model.pkl", "wb"))

# ---------------- Accuracy ---------------- #

print("Linear Regression Accuracy:")
print(lr_model.score(X_test, y_test))

print("Random Forest Accuracy:")
print(rf_model.score(X_test, y_test))

print("XGBoost Accuracy:")
print(xgb_model.score(X_test, y_test))

print("Models trained successfully!")