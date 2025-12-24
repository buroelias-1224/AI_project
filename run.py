#!/usr/bin/env python
"""
Football Match Predictor - Main Runner
"""
import subprocess
import sys
import os


def main():
    """Run the Streamlit app"""
    print("⚽ Football Match Predictor")
    print("=" * 50)

    # Check if required files exist
    required_files = [
        "data/results.csv",
        "model/football_model.pkl",
        "model/football_model_xgb_final.pkl",
        "model/home_encoder.pkl",
        "model/away_encoder.pkl"
    ]

    missing_files = []
    for file in required_files:
        if not os.path.exists(file):
            missing_files.append(file)

    if missing_files:
        print("❌ Missing files detected:")
        for file in missing_files:
            print(f"  - {file}")

        if "model/football_model.pkl" in missing_files:
            print("\n📊 Training models first...")
            try:
                subprocess.run([sys.executable, "train_model.py"], check=True)
                print("✅ Models trained successfully!")
            except subprocess.CalledProcessError as e:
                print(f"❌ Error training models: {e}")
                sys.exit(1)

    print("\n Starting Streamlit app...")
    print("Open your browser to http://localhost:8501")
    print("Press Ctrl+C to stop the app\n")

    # Run Streamlit
    subprocess.run([sys.executable, "-m", "streamlit", "run", "app/app.py"])


if __name__ == "__main__":
    main()