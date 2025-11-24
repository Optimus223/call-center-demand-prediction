from prophet import Prophet
import pandas as pd
import joblib
from pathlib import Path


def train_prophet_model(df):
    print("\n[2/4] 🇫🇷 Entraînement Prophet... | 🇬🇧 Training Prophet model...")

    # Prophet requires columns 'ds' and 'y'
    df_p = df.rename(columns={'date': 'ds', 'call_volume': 'y'})

    # Configuration
    m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)

    # Adding Regressors / Ajout des variables explicatives
    m.add_regressor('marketing_campaign')
    m.add_regressor('gov_announcement')
    m.add_regressor('temperature')
    m.add_regressor('spot_price')

    # Fit
    m.fit(df_p)

    # Save
    root = Path(__file__).parent.parent
    model_path = root / 'models' / 'prophet_model.pkl'
    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(m, model_path)
    print(f"✅ Prophet Model -> {model_path}")
    return m