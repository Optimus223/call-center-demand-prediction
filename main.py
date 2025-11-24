from src.data_generator import generate_data
from src.train_prophet import train_prophet_model
from src.train_xgboost import train_xgboost_model


def main():
    print("🚀 B2B Call Prediction Pipeline Started")
    print("=" * 40)

    # 1. Data / Données
    df = generate_data()

    # 2. Prophet Model
    _ = train_prophet_model(df)

    # 3. XGBoost Model
    _ = train_xgboost_model(df)

    print("=" * 40)
    print("🏁 Pipeline Finished / Terminé !")


if __name__ == "__main__":
    main()