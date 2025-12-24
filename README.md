# Football Match Outcome Predictor

This project predicts football match outcomes using machine learning.

## Models Used
- Logistic Regression
- Random Forest Classifier

## Best Model
Random Forest achieved the highest accuracy.

## How to Run

1. Install dependencies
   pip install -r requirements.txt

2. Train the model
   python model/train_model.py

3. Run the app
   streamlit run app/app.py
4. Football Match Result Prediction Project

This project trains machine learning models to predict football match results (Home Win, Draw, Away Win) using historical match data.

 What the Project Does

Loads past football match results from a CSV file

Creates advanced features such as:

Team Elo ratings

Last 5 matches performance (wins & goals)

Home advantage

Head-to-head statistics between teams

Encodes team names into numeric values

Trains two models:

Random Forest

XGBoost

Evaluates model performance using accuracy, confusion matrix, and classification report

Compares both models on random match samples

Saves trained models and encoders for future predictions

Machine Learning Models Used

Random Forest Classifier

XGBoost Classifier

Output

The project predicts:

Home Win

Draw

Away Win

 Saved Files

After training, the following files are saved:

football_model.pkl (Random Forest)

football_model_xgb_final.pkl (XGBoost)

home_encoder.pkl

away_encoder.pkl

elo_ratings.pkl

h2h_stats.pkl

These files can be reused to make predictions without retraining.

 Goal

To build a reliable football match prediction system using data-driven features and ensemble learning algorithms.
