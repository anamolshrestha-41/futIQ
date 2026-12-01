from pathlib import Path
import sys
root_dir=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root_dir))
from src.predict import load_history
from src.features import get_team_features

history = load_history()

team = "Arsenal"
fixture_date = "2021-05-24"

features = get_team_features(
    history,
    team,
    fixture_date
)

print(features)


from src.predict import predict_match

result = predict_match(
    home_team="Arsenal",
    away_team="Chelsea",
    fixture_date="2021-05-24"
)

print("\nMATCH PREDICTION")
print("----------------------")

print(
    result["home_team"],
    "vs",
    result["away_team"]
)

print(
    "Prediction:",
    result["predicted_result_name"]
)

print("\nProbabilities:")

for outcome, probability in result["probabilities"].items():
    print(
        outcome,
        f"{probability * 100:.2f}%"
    )
