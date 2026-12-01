import joblib
import pandas as pd
from pathlib import Path
import pandas as pd
from src.features import get_team_features
# Project root directory
root_dir = Path(__file__).resolve().parents[1]

# File paths
model_path = root_dir / "models" / "futiq_best_model.joblib"
data_path = root_dir / "data" / "processed" / "epl_matches_clean.csv"


def load_model():
    bundle = joblib.load(model_path)
    return bundle


def load_history():
    history = pd.read_csv(data_path)
    history["Date"] = pd.to_datetime(history["Date"])
    return history

def predict_match(home_team, away_team, fixture_date):

    # Load trained model and its information
    bundle = load_model()

    model = bundle["model"]
    label_encoder = bundle["label_encoder"]
    feature_columns = bundle["feature_columns"]

    # Load historical matches
    history = load_history()

    # Generate home team features
    home_features = get_team_features(
        history,
        home_team,
        fixture_date
    )

    # Generate away team features
    away_features = get_team_features(
        history,
        away_team,
        fixture_date
    )

    # Add Home and Away prefixes
    combined_features = {}

    for name, value in home_features.items():
        combined_features[f"Home{name}"] = value

    for name, value in away_features.items():
        combined_features[f"Away{name}"] = value

    # Arrange features in the exact training order
    input_data = pd.DataFrame(
        [combined_features]
    )

    missing_features = [
        col for col in feature_columns
        if col not in input_data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    input_data = input_data[feature_columns]

    # Predict probabilities
    probabilities = model.predict_proba(input_data)[0]

    # Convert encoded model classes into H, D, A labels
    model_classes = label_encoder.inverse_transform(
        model.classes_
    )

    probability_results = {
        label: float(probability)
        for label, probability in zip(
            model_classes,
            probabilities
        )
    }

    # Find the predicted outcome
    predicted_result = max(
        probability_results,
        key=probability_results.get
    )

    result_names = {
        "HW": "Home Win",
        "D": "Draw",
        "AW": "Away Win"
    }

    return {
        "home_team": home_team,
        "away_team": away_team,
        "predicted_result": predicted_result,
        "predicted_result_name": result_names[predicted_result],
        "probabilities": probability_results
    }
