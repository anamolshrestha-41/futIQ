import streamlit as st
import pandas as pd
from pathlib import Path
import sys
root_dir=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root_dir))
from src.predict import load_history, predict_match


# -----------------------------
# Page configuration
# -----------------------------

st.set_page_config(
    page_title="FutIQ | Match Prediction",
    page_icon="⚽︎",
    layout="wide"
)

# -----------------------------
# Custom UI Styling
# -----------------------------

st.markdown("""
<style>

/* Main application */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Main title */
h1 {
    font-weight: 800;
    letter-spacing: -1px;
}

/* Section headings */
h2, h3 {
    font-weight: 700;
}

/* Buttons */
.stButton > button {
    border-radius: 10px;
    font-weight: 600;
    min-height: 45px;
    transition: all 0.2s ease;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: rgba(128, 128, 128, 0.08);
    padding: 16px;
    border-radius: 12px;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border-radius: 10px;
    overflow: hidden;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    border-right: 1px solid rgba(128, 128, 128, 0.2);
}

</style>
""", unsafe_allow_html=True)


st.title("⚽︎ FutIQ")

st.subheader(
    "Football Intelligence and Match Prediction"
)

st.markdown(
    "Explore historical football data, compare teams, "
    "and generate machine learning-based match predictions."
)

st.divider()

# -----------------------------
# Load historical data
# -----------------------------

@st.cache_data
def get_history():
    return load_history()


try:
    history = get_history()

except Exception as e:
    st.error(f"Could not load historical data: {e}")
    st.stop()


# -----------------------------
# Sidebar Branding
# -----------------------------

with st.sidebar:

    st.title("⚽︎ FutIQ")

    st.caption(
        "Football Intelligence & Analytics"
    )

    st.divider()

    st.subheader("Platform")

    st.write("🤖 ML Match Prediction")
    st.write("📊 Historical Analytics")
    st.write("⚔️ Team Comparison")

    st.divider()

    st.subheader("Dataset Information")

    st.write("Competition: English Premier League")

    st.write("Seasons: 2010/11 – 2020/21")

    st.write(
        f"Historical matches: {len(history):,}"
    )

    st.divider()

    st.caption(
        "FutIQ | Football Analytics Project"
    )


# -----------------------------
# System information
# -----------------------------

col1, col2 = st.columns(2)

with col1:
    st.success("Historical dataset connected")

with col2:
    st.success("Prediction engine connected")

st.divider()


# -----------------------------
# Match prediction interface
# -----------------------------

st.header("⚽ Match Predictor")

st.write("Select two teams and a fixture date.")

teams = sorted(
    set(history["HomeTeam"].unique()) |
    set(history["AwayTeam"].unique())
)

col1, col2 = st.columns(2)

with col1:
    home_team = st.selectbox(
        "Home Team",
        teams,
        index=teams.index("Arsenal") if "Arsenal" in teams else 0
    )

with col2:
    away_options = [team for team in teams if team != home_team]

    away_team = st.selectbox(
        "Away Team",
        away_options,
        index=away_options.index("Chelsea")
        if "Chelsea" in away_options else 0
    )


# Default date: one day after the latest historical match
latest_date = history["Date"].max()
default_date = (latest_date + pd.Timedelta(days=1)).date()

fixture_date = st.date_input(
    "Fixture Date",
    value=default_date
)


# -----------------------------
# Prediction button
# -----------------------------

if st.button("Predict Match", type="primary", use_container_width=True):

    try:
        result = predict_match(
            home_team=home_team,
            away_team=away_team,
            fixture_date=fixture_date
        )

        st.divider()
        st.header("Prediction Result")

        st.subheader(
            f"{home_team} vs {away_team}"
        )

        st.success(
            f"Predicted Outcome: {result['predicted_result_name']}"
        )

        st.write("### Outcome Probabilities")

        probabilities = result["probabilities"]

        labels = {
            "HW": "Home Win",
            "D": "Draw",
            "AW": "Away Win"
        }

        for outcome in ["HW", "D", "AW"]:

            if outcome in probabilities:

                probability = probabilities[outcome]

                st.write(
                    f"**{labels[outcome]}: "
                    f"{probability * 100:.2f}%**"
                )

                st.progress(probability)

        st.caption(
            "Predictions are based on historical data and "
            "are not guarantees of actual match results."
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")


# -----------------------------
# Dataset limitation
# -----------------------------

st.divider()

st.info(
    "Dataset limitation: This version uses historical EPL "
    "data from 2010/11 to 2020/21. It does not include "
    "current team performance or live match information."
)


# -----------------------------
# Historical Analytics
# -----------------------------

st.divider()

st.header("Historical Performance Analytics")

st.write(
    "Explore team performance using historical EPL match results."
)

# Overall statistics
total_matches = len(history)

total_teams = len(
    set(history["HomeTeam"].unique()) |
    set(history["AwayTeam"].unique())
)

col1, col2 = st.columns(2)

with col1:
    st.metric("Total Matches", f"{total_matches:,}")

with col2:
    st.metric("Total Teams", total_teams)


# Prepare home team statistics
home_stats = pd.DataFrame({
    "Team": history["HomeTeam"],
    "Played": 1,
    "Wins": (history["HomeGoals"] > history["AwayGoals"]).astype(int),
    "Draws": (history["HomeGoals"] == history["AwayGoals"]).astype(int),
    "Losses": (history["HomeGoals"] < history["AwayGoals"]).astype(int),
    "GoalsFor": history["HomeGoals"],
    "GoalsAgainst": history["AwayGoals"]
})


# Prepare away team statistics
away_stats = pd.DataFrame({
    "Team": history["AwayTeam"],
    "Played": 1,
    "Wins": (history["AwayGoals"] > history["HomeGoals"]).astype(int),
    "Draws": (history["AwayGoals"] == history["HomeGoals"]).astype(int),
    "Losses": (history["AwayGoals"] < history["HomeGoals"]).astype(int),
    "GoalsFor": history["AwayGoals"],
    "GoalsAgainst": history["HomeGoals"]
})


# Combine home and away statistics
team_stats = pd.concat(
    [home_stats, away_stats],
    ignore_index=True
)


# Calculate total performance for every team
team_stats = (
    team_stats
    .groupby("Team")
    .sum()
    .reset_index()
)


# Calculate additional statistics
team_stats["GoalDifference"] = (
    team_stats["GoalsFor"] -
    team_stats["GoalsAgainst"]
)

team_stats["WinRate"] = (
    team_stats["Wins"] /
    team_stats["Played"] * 100
).round(2)


# -----------------------------
# Top Teams
# -----------------------------

st.subheader("Top Teams by Wins")

top_teams = team_stats.sort_values(
    "Wins",
    ascending=False
).head(10)

st.bar_chart(
    top_teams.set_index("Team")["Wins"]
)


# -----------------------------
# Individual Team Analysis
# -----------------------------

st.subheader("🔍 Individual Team Analysis")

selected_team = st.selectbox(
    "Select a Team",
    sorted(team_stats["Team"].unique()),
    key="analytics_team"
)

team_data = team_stats[
    team_stats["Team"] == selected_team
].iloc[0]


col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Matches Played", int(team_data["Played"]))

with col2:
    st.metric("Wins", int(team_data["Wins"]))

with col3:
    st.metric("Win Rate", f"{team_data['WinRate']}%")


col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Draws", int(team_data["Draws"]))

with col2:
    st.metric("Losses", int(team_data["Losses"]))

with col3:
    st.metric("Goal Difference", int(team_data["GoalDifference"]))


st.subheader(f"⚽︎ {selected_team} Goal Statistics")

goal_data = pd.DataFrame({
    "Metric": ["Goals Scored", "Goals Conceded"],
    "Goals": [
        team_data["GoalsFor"],
        team_data["GoalsAgainst"]
    ]
})

st.bar_chart(
    goal_data.set_index("Metric")
)


# Display complete team statistics
st.subheader("Complete Team Statistics")

st.dataframe(
    team_stats.sort_values("Wins", ascending=False),
    use_container_width=True
)


# -----------------------------
# Team Comparison Dashboard
# -----------------------------

st.divider()

st.header("Team Comparison")

st.write(
    "Compare the historical performance of two EPL teams."
)

# Team selection
col1, col2 = st.columns(2)

available_teams = sorted(team_stats["Team"].unique())

with col1:
    team_a = st.selectbox(
        "Select First Team",
        available_teams,
        index=available_teams.index("Arsenal")
        if "Arsenal" in available_teams else 0,
        key="compare_team_a"
    )

with col2:
    team_b_options = [
        team for team in available_teams
        if team != team_a
    ]

    team_b = st.selectbox(
        "Select Second Team",
        team_b_options,
        index=team_b_options.index("Chelsea")
        if "Chelsea" in team_b_options else 0,
        key="compare_team_b"
    )


# Get team statistics
data_a = team_stats[
    team_stats["Team"] == team_a
].iloc[0]

data_b = team_stats[
    team_stats["Team"] == team_b
].iloc[0]


# -----------------------------
# Performance Summary
# -----------------------------

st.subheader("Performance Summary")

comparison_data = pd.DataFrame({
    "Metric": [
        "Matches Played",
        "Wins",
        "Draws",
        "Losses",
        "Goals Scored",
        "Goals Conceded",
        "Goal Difference",
        "Win Rate (%)"
    ],

    team_a: [
        data_a["Played"],
        data_a["Wins"],
        data_a["Draws"],
        data_a["Losses"],
        data_a["GoalsFor"],
        data_a["GoalsAgainst"],
        data_a["GoalDifference"],
        data_a["WinRate"]
    ],

    team_b: [
        data_b["Played"],
        data_b["Wins"],
        data_b["Draws"],
        data_b["Losses"],
        data_b["GoalsFor"],
        data_b["GoalsAgainst"],
        data_b["GoalDifference"],
        data_b["WinRate"]
    ]
})

st.dataframe(
    comparison_data,
    hide_index=True,
    use_container_width=True
)


# -----------------------------
# Win Comparison
# -----------------------------

st.subheader("Wins Comparison")

wins_chart = pd.DataFrame({
    "Team": [team_a, team_b],
    "Wins": [
        data_a["Wins"],
        data_b["Wins"]
    ]
})

st.bar_chart(
    wins_chart.set_index("Team")
)


# -----------------------------
# Goal Comparison
# -----------------------------

st.subheader("⚽︎ Goals Comparison")

goals_chart = pd.DataFrame({
    "Team": [team_a, team_b],
    "Goals Scored": [
        data_a["GoalsFor"],
        data_b["GoalsFor"]
    ],
    "Goals Conceded": [
        data_a["GoalsAgainst"],
        data_b["GoalsAgainst"]
    ]
})

st.bar_chart(
    goals_chart.set_index("Team")
)


# -----------------------------
# Win Rate Comparison
# -----------------------------

st.subheader("Win Rate Comparison")

win_rate_chart = pd.DataFrame({
    "Team": [team_a, team_b],
    "Win Rate (%)": [
        data_a["WinRate"],
        data_b["WinRate"]
    ]
})

st.bar_chart(
    win_rate_chart.set_index("Team")
)

