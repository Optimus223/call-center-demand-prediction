import pandas as pd
import numpy as np
from pathlib import Path


def generate_data():
    """
    Génère un dataset fictif de volume d'appels.
    Generates a synthetic call volume dataset.
    """
    print("[1/4] 🇫🇷 Génération des données... | 🇬🇧 Generating synthetic data...")

    dates = pd.date_range(start='2021-01-01', end='2023-12-31', freq='D')
    df = pd.DataFrame({'date': dates})
    n = len(df)

    # --- Time Components / Composants Temporels ---
    trend = np.linspace(1000, 1200, n)

    day_of_week = df['date'].dt.dayofweek
    weekly_seasonality = np.where(day_of_week < 5, 500 - (day_of_week * 50), 50)

    yearly_seasonality = 200 * np.cos(2 * np.pi * df['date'].dt.dayofyear / 365)

    # --- Exogenous Variables / Variables Exogènes ---

    # 1. Weather/Météo
    df['temperature'] = 15 + 10 * np.sin(2 * np.pi * (df['date'].dt.dayofyear - 100) / 365)
    df['temperature'] += np.random.normal(0, 3, n)

    # 2. Marketing
    df['marketing_campaign'] = np.random.choice([0, 1], size=n, p=[0.95, 0.05])

    # 3. Gov Announcements
    df['gov_announcement'] = np.random.choice([0, 1], size=n, p=[0.99, 0.01])

    # 4. Market Price / Prix Marché (C'est celle qui te manquait !)
    df['spot_price'] = np.random.normal(100, 10, n)
    mask_crisis = (df['date'] >= '2022-09-01') & (df['date'] <= '2022-12-31')
    df.loc[mask_crisis, 'spot_price'] += 150

    # --- Target Calculation / Calcul du Volume ---
    base = trend + weekly_seasonality + yearly_seasonality

    impacts = (df['marketing_campaign'] * 300) + \
              (df['gov_announcement'] * 800) + \
              (np.where(df['temperature'] < 5, 200, 0)) + \
              (np.where(df['spot_price'] > 200, 400, 0))

    df['call_volume'] = (base + impacts + np.random.normal(0, 50, n)).clip(lower=0).astype(int)

    # Save / Sauvegarde
    root = Path(__file__).parent.parent
    output_path = root / 'data' / 'raw'
    output_path.mkdir(parents=True, exist_ok=True)

    file_path = output_path / 'dataset.csv'
    df.to_csv(file_path, index=False)
    print(f"✅ 🇫🇷 Sauvegardé dans : {file_path}")

    return df