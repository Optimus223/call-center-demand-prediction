import xgboost as xgb
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error
from src.features import create_xgb_features
from pathlib import Path


def train_xgboost_model(df):
    print("\n[3/4] 🇫🇷 Entraînement XGBoost... | 🇬🇧 Training XGBoost model...")

    # 1. Feature Engineering
    df_processed = create_xgb_features(df)

    # 2. Features & Target
    features = ['day_of_week', 'month', 'day_of_year',
                'temperature', 'marketing_campaign', 'gov_announcement', 'spot_price',
                'lag_1', 'lag_7', 'rolling_mean_7']
    target = 'call_volume'

    X = df_processed[features]
    y = df_processed[target]

    # 3. Time Series Split (No shuffling / Pas de mélange aléatoire)
    split_point = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_point], X.iloc[split_point:]
    y_train, y_test = y.iloc[:split_point], y.iloc[split_point:]

    # 4. Training / Entraînement
    model = xgb.XGBRegressor(n_estimators=1000, learning_rate=0.01, early_stopping_rounds=50)
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    # 5. Evaluation
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    print(f"📊 XGBoost MAE: {mae:.2f} calls/appels")

    # 6. Feature Importance (Display only / Affichage uniquement)
    importance = model.feature_importances_
    feat_importances = pd.Series(importance, index=features)
    print("\n--- 🏆 TOP 3 FEATURES (INFLUENCE) ---")
    print(feat_importances.nlargest(3))

    # 7. Save
    root = Path(__file__).parent.parent
    model_path = root / 'models' / 'xgboost_model.json'
    model_path.parent.mkdir(parents=True, exist_ok=True)

    model.save_model(model_path)
    print(f"✅ XGBoost Model -> {model_path}")
    return model