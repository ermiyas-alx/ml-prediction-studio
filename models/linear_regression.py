import numpy as np
from sklearn.linear_model import LinearRegression
import joblib

training_features = np.array([[50, 1], [80, 2], [100, 3], [120, 3], [150, 4], [180, 4]])
target_prices = np.array([100000, 160000, 210000, 240000, 300000, 350000])

house_price_model = LinearRegression()

house_price_model.fit(training_features, target_prices)

model_path = "saved_models/house_price_model.pkl"

joblib.dump(house_price_model, model_path)

print("House price model trained successfully")
print("Coefficients:", house_price_model.coef_)
print("Intercept:", house_price_model.intercept_)
