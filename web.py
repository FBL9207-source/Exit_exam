import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)
folder = Path(__file__).parent

# Load the trained model.
with (folder / "model.pkl").open("rb") as file:
    model = pickle.load(file)

if not hasattr(model, "feature_names_in_"):
    raise RuntimeError("The model has no saved feature names. Run model.py again.")

model_features = list(model.feature_names_in_)

# Read the survey data to get the form fields and dropdown choices.
data = pd.read_csv(folder / "G1.csv")
data = data.drop(columns=["Response_ID", "Timestamp"], errors="ignore")
data = data.dropna(subset=["Best_Shopping_Mode"])
features = data.drop(columns=["Best_Shopping_Mode"])

text_columns = features.select_dtypes(exclude="number").columns.tolist()
number_columns = features.select_dtypes(include="number").columns.tolist()

# Fill missing values the same way as in model.py.
for column in text_columns:
    features[column] = features[column].fillna(features[column].mode()[0])

for column in number_columns:
    features[column] = features[column].fillna(features[column].median())

# Create dropdown choices for text questions.
choices = {
    column: sorted(features[column].astype(str).unique())
    for column in text_columns
}

# Create the list of questions used by index.html.
form_fields = []
for column in features.columns:
    if column in text_columns:
        field_type = "select"
    else:
        field_type = "number"

    form_fields.append({
        "name": column,
        "label": column.replace("_", " "),
        "type": field_type,
        "choices": choices.get(column, []),
    })


@app.route("/", methods=["GET", "POST"])
def home():
    error = None

    if request.method == "POST":
        answers = {}

        # Get the selected answers from dropdowns.
        for column in text_columns:
            answer = request.form.get(column, "")

            if answer not in choices[column]:
                error = f"Please choose an answer for {column.replace('_', ' ')}."
                break

            answers[column] = answer

        # Get the numeric answers from the form.
        if error is None:
            try:
                for column in number_columns:
                    answers[column] = float(request.form.get(column, ""))
            except ValueError:
                error = "Please enter a valid number in every number field."

        if error is None:
            # Put answers in a table for the model.
            row = pd.DataFrame([answers], columns=features.columns)

            # Use the same one-hot encoding as model.py.
            for column in text_columns:
                row[column] = pd.Categorical(
                    row[column],
                    categories=choices[column],
                )

            row = pd.get_dummies(row, drop_first=True, dtype=int)

            # Match the exact feature columns and order used during training.
            row = row.reindex(columns=model_features, fill_value=0)

            prediction = str(model.predict(row)[0])

            # Show the prediction on a separate page.
            return render_template("result.html", prediction=prediction)

    # Show the form again if there was an error.
    return render_template(
        "index.html",
        fields=form_fields,
        error=error,
        answers=request.form,
    )


if __name__ == "__main__":
    app.run(debug=False)