import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier




os.makedirs("model/model", exist_ok=True)

# Load dataset(df = dataFrame)

df = pd.read_csv("data/results.csv")

df = df[['HomeTeam', 'AwayTeam',
         'FullTimeHomeGoals', 'FullTimeAwayGoals',
         'FullTimeResult']]


df['result'] = df['FullTimeResult'].map({'H': 2, 'D': 1, 'A': 0})




teams = pd.concat([df['HomeTeam'], df['AwayTeam']]).unique()
elo = {team: 1500 for team in teams}
K = 20

def expected_score(a, b):
    return 1 / (1 + 10 ** ((b - a) / 400))

home_elo, away_elo = [], []

for _, row in df.iterrows():
    h, a = row['HomeTeam'], row['AwayTeam']
    home_elo.append(elo[h])
    away_elo.append(elo[a])

    if row['FullTimeResult'] == 'H':
        sh, sa = 1, 0
    elif row['FullTimeResult'] == 'D':
        sh, sa = 0.5, 0.5
    else:
        sh, sa = 0, 1

    eh = expected_score(elo[h], elo[a])
    ea = expected_score(elo[a], elo[h])

    elo[h] += K * (sh - eh)
    elo[a] += K * (sa - ea)

df['HomeElo'] = home_elo
df['AwayElo'] = away_elo




df['HomeAdvantage'] = 1


df['HomeTeam_Last5Wins'] = (
    df.groupby('HomeTeam')['FullTimeResult']
    .apply(lambda x: (x == 'H').rolling(5, min_periods=1).sum())
    .reset_index(level=0, drop=True)
)

df['AwayTeam_Last5Wins'] = (
    df.groupby('AwayTeam')['FullTimeResult']
    .apply(lambda x: (x == 'A').rolling(5, min_periods=1).sum())
    .reset_index(level=0, drop=True)
)


df['HomeTeam_Last5Goals'] = (
    df.groupby('HomeTeam')['FullTimeHomeGoals']
    .rolling(5, min_periods=1).mean()
    .reset_index(level=0, drop=True)
)

df['AwayTeam_Last5Goals'] = (
    df.groupby('AwayTeam')['FullTimeAwayGoals']
    .rolling(5, min_periods=1).mean()
    .reset_index(level=0, drop=True)
)




df['HeadToHead_HomeWins'] = 0
df['HeadToHead_AwayWins'] = 0
h2h = {}

for i, row in df.iterrows():
    key = (row['HomeTeam'], row['AwayTeam'])
    if key in h2h:
        df.at[i, 'HeadToHead_HomeWins'] = h2h[key][0]
        df.at[i, 'HeadToHead_AwayWins'] = h2h[key][1]

    if row['FullTimeResult'] == 'H':
        h2h[key] = [h2h.get(key, [0, 0])[0] + 1, h2h.get(key, [0, 0])[1]]
    elif row['FullTimeResult'] == 'A':
        h2h[key] = [h2h.get(key, [0, 0])[0], h2h.get(key, [0, 0])[1] + 1]
    else:
        h2h[key] = h2h.get(key, [0, 0])




X = df[['HomeTeam', 'AwayTeam', 'HomeAdvantage',
        'HomeTeam_Last5Wins', 'AwayTeam_Last5Wins',
        'HomeTeam_Last5Goals', 'AwayTeam_Last5Goals',
        'HomeElo', 'AwayElo',
        'HeadToHead_HomeWins', 'HeadToHead_AwayWins']].copy()

y = df['result']

le_home = LabelEncoder()
le_away = LabelEncoder()

X.loc[:, 'HomeTeam'] = le_home.fit_transform(X['HomeTeam'])
X.loc[:, 'AwayTeam'] = le_away.fit_transform(X['AwayTeam'])

X = X.apply(pd.to_numeric)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)




rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    random_state=42,
    class_weight='balanced'
)
rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)
print("\nRandom Forest Accuracy:", accuracy_score(y_test, rf_pred))

joblib.dump(rf, "model/football_model.pkl")  # Changed from football_model_rf.pkl




xgb = XGBClassifier(
    n_estimators=400,
    learning_rate=0.1,
    max_depth=6,
    objective='multi:softmax',
    num_class=3,
    eval_metric='mlogloss'
)

xgb.fit(X_train, y_train)
xgb_pred = xgb.predict(X_test)

print("\nXGBoost Accuracy:", accuracy_score(y_test, xgb_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, xgb_pred))
print("\nClassification Report:\n", classification_report(y_test, xgb_pred))

# ===============================
# Compare RF vs XGB on 15 random samples
# ===============================

# Pick 15 random samples from test set
sample_idx = np.random.choice(X_test.index, size=15, replace=False)

X_sample = X_test.loc[sample_idx]
y_true_sample = y_test.loc[sample_idx]

# Predictions
rf_sample_pred = rf.predict(X_sample)
xgb_sample_pred = xgb.predict(X_sample)

# Build comparison DataFrame
comparison_df = pd.DataFrame({
    "Actual_Result": y_true_sample.values,
    "RF_Prediction": rf_sample_pred,
    "XGB_Prediction": xgb_sample_pred
}, index=sample_idx)

# Optional: map results back to labels
result_map = {2: "Home Win", 1: "Draw", 0: "Away Win"}
comparison_df = comparison_df.replace(result_map)

print("\n📊 Model Comparison on 15 Random Matches:\n")
print(comparison_df)

# Accuracy on the 15 samples
rf_acc_15 = accuracy_score(y_true_sample, rf_sample_pred)
xgb_acc_15 = accuracy_score(y_true_sample, xgb_sample_pred)

print("\n🎯 Accuracy on 15 random samples:")
print(f"Random Forest: {rf_acc_15:.2f}")
print(f"XGBoost:       {xgb_acc_15:.2f}")





joblib.dump(xgb, "model/football_model_xgb_final.pkl")
joblib.dump(le_home, "model/home_encoder.pkl")
joblib.dump(le_away, "model/away_encoder.pkl")


joblib.dump(elo, "model/elo_ratings.pkl")
joblib.dump(h2h, "model/h2h_stats.pkl")

print("\n✅ Models and encoders saved successfully.")
print("Model files created:")
print("  - football_model.pkl (Random Forest)")
print("  - football_model_xgb_final.pkl (XGBoost)")
print("  - home_encoder.pkl")
print("  - away_encoder.pkl")
print("  - elo_ratings.pkl")
print("  - h2h_stats.pkl")