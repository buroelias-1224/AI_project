import streamlit as st
import joblib
import pandas as pd
import numpy as np
import os
import sys


# Add parent directory to path to import from root

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# Load models & encoders with error handling

try:

    rf_model = joblib.load("model/football_model.pkl")
    xgb_model = joblib.load("model/football_model_xgb_final.pkl")
    le_home = joblib.load("model/home_encoder.pkl")
    le_away = joblib.load("model/away_encoder.pkl")


    try:
        elo = joblib.load("model/elo_ratings.pkl")
        h2h = joblib.load("model/h2h_stats.pkl")
    except:

        elo = None
        h2h = None

    print("✅ All models loaded successfully!")
except FileNotFoundError as e:
    st.error(f"❌ Model file not found: {e}")
    st.error("Please make sure train_model.py has been run successfully.")
    st.error(f"Current directory: {os.getcwd()}")
    st.error(f"Looking for files in: {os.path.join(os.getcwd(), 'model')}")
    st.stop()




try:
    df = pd.read_csv("data/results.csv")
    df = df[['HomeTeam', 'AwayTeam', 'FullTimeHomeGoals', 'FullTimeAwayGoals', 'FullTimeResult']]
    print("✅ Data loaded successfully!")
except FileNotFoundError:
    st.error("❌ Data file not found: data/results.csv")
    st.error(f"Current directory: {os.getcwd()}")
    st.error(f"Files in data directory: {os.listdir('data') if os.path.exists('data') else 'data folder not found'}")
    st.stop()



if elo is None:
    st.info("Computing Elo ratings...")
    teams = pd.concat([df['HomeTeam'], df['AwayTeam']]).unique()
    elo = {team: 1500 for team in teams}
    K = 20


    def expected_score(a, b):
        return 1 / (1 + 10 ** ((b - a) / 400))


    for _, row in df.iterrows():
        h, a, r = row['HomeTeam'], row['AwayTeam'], row['FullTimeResult']
        if r == 'H':
            sh, sa = 1, 0
        elif r == 'D':
            sh, sa = 0.5, 0.5
        else:
            sh, sa = 0, 1
        eh = expected_score(elo[h], elo[a])
        ea = expected_score(elo[a], elo[h])
        elo[h] += K * (sh - eh)
        elo[a] += K * (sa - ea)




df['HomeLast5Wins'] = df.groupby('HomeTeam')['FullTimeResult'].apply(
    lambda x: (x == 'H').rolling(5, min_periods=1).sum()
).reset_index(level=0, drop=True)

df['AwayLast5Wins'] = df.groupby('AwayTeam')['FullTimeResult'].apply(
    lambda x: (x == 'A').rolling(5, min_periods=1).sum()
).reset_index(level=0, drop=True)

df['HomeLast5Goals'] = df.groupby('HomeTeam')['FullTimeHomeGoals'].rolling(
    5, min_periods=1).mean().reset_index(level=0, drop=True)

df['AwayLast5Goals'] = df.groupby('AwayTeam')['FullTimeAwayGoals'].rolling(
    5, min_periods=1).mean().reset_index(level=0, drop=True)




if h2h is None:
    h2h = {}
    for _, row in df.iterrows():
        key = (row['HomeTeam'], row['AwayTeam'])
        if row['FullTimeResult'] == 'H':
            h2h[key] = [h2h.get(key, [0, 0])[0] + 1, h2h.get(key, [0, 0])[1]]
        elif row['FullTimeResult'] == 'A':
            h2h[key] = [h2h.get(key, [0, 0])[0], h2h.get(key, [0, 0])[1] + 1]
        else:
            h2h[key] = h2h.get(key, [0, 0])




st.set_page_config(page_title="Football Predictor", page_icon="⚽", layout="wide")
st.title("⚽ Football Match Predictor")

st.markdown("""
This app predicts football match outcomes using two machine learning models:
- **Random Forest** (Accuracy: 65.3%)
- **XGBoost** (Accuracy: 63.5%)

Select teams below to get predictions!
""")

col1, col2 = st.columns(2)

with col1:
    home_team = st.selectbox("🏠 **Home Team**", sorted(le_home.classes_))

with col2:
    away_team = st.selectbox("✈️ **Away Team**", sorted(le_away.classes_))




if home_team == away_team:
    st.warning("⚠️ Please select different teams for home and away.")
else:
    if st.button(" **Predict Match Outcome**", type="primary", use_container_width=True):
        with st.spinner("Calculating predictions..."):
            # Get recent form stats
            try:
                home_wins = df[df['HomeTeam'] == home_team]['HomeLast5Wins'].iloc[-1]
            except:
                home_wins = 0

            try:
                away_wins = df[df['AwayTeam'] == away_team]['AwayLast5Wins'].iloc[-1]
            except:
                away_wins = 0

            try:
                home_goals = df[df['HomeTeam'] == home_team]['HomeLast5Goals'].iloc[-1]
            except:
                home_goals = 0

            try:
                away_goals = df[df['AwayTeam'] == away_team]['AwayLast5Goals'].iloc[-1]
            except:
                away_goals = 0

            home_adv = 1
            home_elo_val = elo.get(home_team, 1500)
            away_elo_val = elo.get(away_team, 1500)
            h2h_home_wins, h2h_away_wins = h2h.get((home_team, away_team), [0, 0])


            try:
                home_enc = le_home.transform([home_team])[0]
                away_enc = le_away.transform([away_team])[0]
            except ValueError as e:
                st.error(f"Team encoding error: {e}")
                st.stop()


            X = np.array([[home_enc, away_enc, home_adv,
                           home_wins, away_wins,
                           home_goals, away_goals,
                           home_elo_val, away_elo_val,
                           h2h_home_wins, h2h_away_wins]])




            rf_pred = rf_model.predict(X)[0]
            xgb_pred = xgb_model.predict(X)[0]

            # Get prediction probabilities
            rf_proba = rf_model.predict_proba(X)[0]
            xgb_proba = xgb_model.predict_proba(X)[0]


            label_map = {0: "✈️ Away Win", 1: "🤝 Draw", 2: "🏠 Home Win"}
            result_labels = ["Away Win", "Draw", "Home Win"]

            st.subheader(" **Prediction Results**")

            # Create columns for side-by-side comparison
            col1, col2 = st.columns(2)

            with col1:
                st.markdown(f"###  Random Forest")
                st.markdown(f"**Prediction:** **{label_map[rf_pred]}**")
                st.markdown("**Confidence:**")
                for i, label in enumerate(result_labels):
                    percentage = rf_proba[i] * 100
                    # Create a color-coded bar
                    st.progress(float(rf_proba[i]), text=f"{label}: {percentage:.1f}%")

            with col2:
                st.markdown(f"###  XGBoost")
                st.markdown(f"**Prediction:** **{label_map[xgb_pred]}**")
                st.markdown("**Confidence:**")
                for i, label in enumerate(result_labels):
                    percentage = xgb_proba[i] * 100
                    st.progress(float(xgb_proba[i]), text=f"{label}: {percentage:.1f}%")

            # Show match details
            st.subheader(" **Match Details**")

            detail_col1, detail_col2, detail_col3 = st.columns(3)

            with detail_col1:
                st.markdown(f"##### 🏠 {home_team}")
                st.markdown(f"**Elo Rating:** {home_elo_val:.0f}")
                st.markdown(f"**Last 5 Wins:** {home_wins:.0f}")
                st.markdown(f"**Last 5 Avg Goals:** {home_goals:.2f}")
                st.markdown(f"**H2H Wins:** {h2h_home_wins}")

            with detail_col2:
                st.markdown("##### 🤝 **VS**")
                elo_diff = home_elo_val - away_elo_val
                if elo_diff > 0:
                    st.markdown(f"**Elo Advantage:** +{elo_diff:.0f}")
                    st.markdown("*(Favors Home Team)*")
                elif elo_diff < 0:
                    st.markdown(f"**Elo Advantage:** {elo_diff:.0f}")
                    st.markdown("*(Favors Away Team)*")
                else:
                    st.markdown("**Elo Advantage:** Even")

                total_h2h = h2h_home_wins + h2h_away_wins
                if total_h2h > 0:
                    st.markdown(f"**H2H Record:** {h2h_home_wins}-{h2h_away_wins}")

            with detail_col3:
                st.markdown(f"##### ✈️ {away_team}")
                st.markdown(f"**Elo Rating:** {away_elo_val:.0f}")
                st.markdown(f"**Last 5 Wins:** {away_wins:.0f}")
                st.markdown(f"**Last 5 Avg Goals:** {away_goals:.2f}")
                st.markdown(f"**H2H Wins:** {h2h_away_wins}")

            # Prediction consensus
            st.subheader(" **Prediction Consensus**")
            if rf_pred == xgb_pred:
                st.success(f"✅ **Both models agree on: {label_map[rf_pred]}**")
            else:
                st.warning(f"⚠️ **Models disagree:**")
                st.info(f"Random Forest: {label_map[rf_pred]} | XGBoost: {label_map[xgb_pred]}")

                # Show which model has higher confidence
                rf_confidence = max(rf_proba)
                xgb_confidence = max(xgb_proba)

                if rf_confidence > xgb_confidence:
                    st.markdown(f"*Random Forest is more confident ({rf_confidence:.1%} vs {xgb_confidence:.1%})*")
                else:
                    st.markdown(f"*XGBoost is more confident ({xgb_confidence:.1%} vs {rf_confidence:.1%})*")


# Sidebar information

with st.sidebar:
    st.title("ℹ️ **Information**")

    st.markdown("""
    ### How it works:
    1. Select home and away teams
    2. Click "Predict Match Outcome"
    3. View predictions from both models

    ### Models used:
    - **Random Forest** (65.3% accuracy)
    - **XGBoost** (63.5% accuracy)

    ### Features:
    - Team Elo ratings
    - Recent form (last 5 matches)
    - Head-to-head history
    - Home advantage

    ### Prediction labels:
    - 🏠 **Home Win**: Home team predicted to win
    - 🤝 **Draw**: Match predicted to end in draw
    - ✈️ **Away Win**: Away team predicted to win
    """)

    st.markdown("---")
    st.markdown("**Note:** Predictions are based on historical data. Real match outcomes may vary.")

    if st.button("🔄 Retrain Models", type="secondary"):
        st.info("To retrain models, run train_model.py from the command line:")
        st.code("python train_model.py")


# Footer

st.markdown("---")
st.caption("Football Match Predictor v1.0 | Models trained with historical match data")