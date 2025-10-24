# diabetes_regression.py

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

class DiabetesModel:
    def __init__(self, model, name):
        self.model = model
        self.name = name
        self.y_pred = None
        self.mse = None
        self.r2 = None

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def evaluate(self, X_test, y_test):
        self.y_pred = self.model.predict(X_test)
        self.mse = mean_squared_error(y_test, self.y_pred)
        self.r2 = r2_score(y_test, self.y_pred)

    def summary(self):
        return {
            "Model": self.name,
            "MSE": round(self.mse, 2),
            "R2 Score": round(self.r2, 2)
        }

# Load dataset
diabetes = load_diabetes()
X = diabetes.data
y = diabetes.target

# Standard data division: 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize models
models = [
    DiabetesModel(LinearRegression(), "Linear Regression"),
    DiabetesModel(DecisionTreeRegressor(random_state=42), "Decision Tree"),
    DiabetesModel(RandomForestRegressor(random_state=42, n_estimators=100), "Random Forest")
]

# Train and evaluate
for model in models:
    model.train(X_train, y_train)
    model.evaluate(X_test, y_test)

# Print performance summaries
for model in models:
    print(model.summary())