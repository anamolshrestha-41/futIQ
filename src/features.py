import pandas as pd
import numpy as np

def get_team_features(history, team, fixture_date, window=5):
    fixture_date= pd.Timestamp(fixture_date)
    matches=history[((history["HomeTeam"]==team)|(history["AwayTeam"]==team))&
                    (history["Date"]<fixture_date)].copy()
    matches=matches.sort_values("Date")

    if matches.empty:
        raise ValueError(f"No historical matches found for {team}")

    is_home=matches["HomeTeam"]==team
    # Calculate goals from the team's perspective
    matches["GoalsFor"] = np.where(
        is_home,
        matches["HomeGoals"],
        matches["AwayGoals"]
    )

    matches["GoalsAgainst"] = np.where(
        is_home,
        matches["AwayGoals"],
        matches["HomeGoals"]
    )

    # Calculate points
    matches["Points"] = np.select(
        [
            matches["GoalsFor"] > matches["GoalsAgainst"],
            matches["GoalsFor"] == matches["GoalsAgainst"]
        ],
        [3, 1],
        default=0
    )

    # Calculate wins
    matches["Win"] = (
        matches["GoalsFor"] > matches["GoalsAgainst"]
    ).astype(int)

    # Select the last five matches
    recent = matches.tail(window)

    # Calculate features
    features = {
        "RecentPoints": recent["Points"].mean(),
        "RecentWinRate": recent["Win"].mean(),
        "RecentGoalsScored": recent["GoalsFor"].mean(),
        "RecentGoalsConceded": recent["GoalsAgainst"].mean(),
        "RecentGoalDifference": (
            recent["GoalsFor"] - recent["GoalsAgainst"]
        ).mean(),
        "MatchesPlayedBefore": len(matches),
        "DaysSinceLastMatch": (
            fixture_date - matches["Date"].iloc[-1]
        ).days
    }

    return features