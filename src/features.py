import pandas as pd


def create_xgb_features(df):
    """
    Prépare les features pour XGBoost.
    XGBoost ne comprend pas les dates, il faut les découper.
    """
    df_xgb = df.copy()

    # 1. Extraction des composants de date
    df_xgb['day_of_week'] = df_xgb['date'].dt.dayofweek
    df_xgb['quarter'] = df_xgb['date'].dt.quarter
    df_xgb['month'] = df_xgb['date'].dt.month
    df_xgb['day_of_year'] = df_xgb['date'].dt.dayofyear

    # 2. Lag Features (Décalages temporels)
    # "Combien d'appels y a-t-il eu il y a 7 jours ?" (Très prédictif)
    df_xgb['lag_1'] = df_xgb['call_volume'].shift(1)  # Hier
    df_xgb['lag_7'] = df_xgb['call_volume'].shift(7)  # Semaine dernière

    # 3. Rolling Mean (Moyenne glissante)
    # Moyenne des appels sur les 7 derniers jours
    df_xgb['rolling_mean_7'] = df_xgb['call_volume'].shift(1).rolling(window=7).mean()

    # Suppression des lignes vides créées par les lags (les 7 premiers jours)
    df_xgb = df_xgb.dropna()

    return df_xgb