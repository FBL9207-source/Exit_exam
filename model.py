import pickle
from pathlib import Path

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split

# Find the CSV file next to this Python file.
folder = Path(__file__).parent
data_file = folder / "G1.csv"
target_column = "Best_Shopping_Mode"

# Load the survey data.
data = pd.read_csv(data_file)

# Remove columns that should not be used for predictions.
data = data.drop(columns=["Response_ID", "Timestamp"], errors="ignore")

# Remove rows that do not have a target answer.
data = data.dropna(subset=[target_column])

# Separate the answers (features) from the answer we want to predict.
X = data.drop(columns=[target_column])
y = data[target_column]

# Fill missing text answers with the most common answer in each column.
text_columns = X.select_dtypes(exclude="number").columns
for column in text_columns:
    X[column] = X[column].fillna(X[column].mode()[0])

# Fill missing number answers with the median for each column.
number_columns = X.select_dtypes(include="number").columns
X[number_columns] = X[number_columns].fillna(X[number_columns].median())

# Convert text answers into numbers the model can use.
X = pd.get_dummies(X, drop_first=True, dtype=int)

# Split the data: use most rows for training and some for a simple accuracy check.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)

# Create and train the Gradient Boosting model.
model = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.09,
    max_depth=3,
    random_state=42,
)
model.fit(X_train, y_train)

print(f"Model accuracy: {model.score(X_test, y_test):.2f}")

# Save the trained model for app.py to load.
model_file = folder / "model.pkl"
with model_file.open("wb") as file:
    pickle.dump(model, file)

print(f"Saved model to: {model_file}")