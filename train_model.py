import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

# Load dataset
df = pd.read_csv("flightticket.csv")

# Input features
X = df.drop("Price", axis=1)

# Target variable
y = df["Price"]

# Categorical columns
categorical_columns = [
    "Airline",
    "Source",
    "Destination",
    "Class"
]

# Numerical columns
numerical_columns = [
    "Duration_Hours",
    "Stops"
]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_columns
        )
    ],
    remainder="passthrough"
)

# Machine Learning model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Create pipeline
pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ]
)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
pipeline.fit(X_train, y_train)

# Save model
with open("flight_price_model.pkl", "wb") as file:
    pickle.dump(pipeline, file)

print("Flight price model trained successfully!")
print("Model saved as flight_price_model.pkl")