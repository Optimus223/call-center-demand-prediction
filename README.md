# Call Center Demand Prediction (B2B Energy Sector) 📞⚡️

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![Model](https://img.shields.io/badge/Model-XGBoost%20%26%20Prophet-orange)](https://xgboost.readthedocs.io/)
[![Status](https://img.shields.io/badge/Status-Completed-green)]()

**[FR]** Projet de Machine Learning pour prédire les volumes d'appels d'un fournisseur d'énergie B2B, en comparant une approche additive (Prophet) et une approche de Gradient Boosting (XGBoost).
<br>
**[EN]** Machine Learning project to forecast B2B energy provider call volumes, comparing an additive approach (Prophet) vs. Gradient Boosting (XGBoost).

---

## 🎯 Project Objective / Objectif

**[EN]**
The goal is to optimize call center staffing by predicting daily call volume (`call_volume`). The model accounts for:
* **Seasonality:** Weekly patterns (High volume on Mondays) and Yearly patterns (Winter peaks).
* **Exogenous Shocks:** Government announcements, Marketing campaigns, and Spot market prices.

**[FR]**
L'objectif est d'optimiser le dimensionnement des équipes en prédisant le volume journalier (`call_volume`). Le modèle prend en compte :
* **Saisonnalité :** Cycles hebdomadaires (Lundis chargés) et annuels (Pics hivernaux).
* **Chocs Exogènes :** Annonces gouvernementales, campagnes Marketing et prix de marché (Spot).

## 📊 Key Results / Résultats Clés

The XGBoost model demonstrated high accuracy in capturing both regular patterns and sudden spikes.
*Le modèle XGBoost a démontré une grande précision pour capturer à la fois les cycles réguliers et les pics soudains.*

| Metric | Score | Interpretation |
| :--- | :--- | :--- |
| **MAE (Mean Absolute Error)** | **78.72** | Average error of ~78 calls per day. <br>*(Erreur moyenne de ~78 appels par jour)* |
| **Error Rate (MAPE)** | **~6.5%** | Highly reliable for staffing planning. <br>*(Très fiable pour le planning)* |

### 🏆 Feature Importance (Top 3 Drivers)
What drives the call volume? / *Qu'est-ce qui fait sonner le téléphone ?*

1.  **`lag_7` (56%)**: Last week's volume is the strongest predictor (Weekly Seasonality).
2.  **`gov_announcement` (16%)**: Political announcements create immediate, massive spikes.
3.  **`marketing_campaign` (8%)**: Commercial actions have a measurable but smaller impact.


## 📷 Visual Insights / Analyse Visuelle

### 1. Market Trend & Volatility / Tendance et Volatilité
![Trend Analysis](img/trend_analysis.png)
> **[EN]** The dataset spans 3 years showing a clear upward trend in call volume, driven by business growth. Note the increasing volatility in late 2022 due to the energy crisis simulation.
> <br>
> **[FR]** Le jeu de données sur 3 ans montre une tendance haussière claire. On note une volatilité accrue fin 2022, simulant l'impact de la crise énergétique sur les sollicitations clients.

### 2. Weekly Seasonality / Saisonnalité Hebdomadaire
![Weekly Seasonality](img/weekly_seasonality.png)
> **[EN]** Classic B2B pattern: Monday is the busiest day (catching up on weekend emails/issues), followed by a gradual decline until Friday. Weekends see near-zero activity.
> <br>
> **[FR]** Motif B2B classique : Le Lundi est le jour le plus chargé (rattrapage du week-end), suivi d'une baisse progressive jusqu'au Vendredi. Activité quasi-nulle le week-end.

### 3. Exogenous Shocks Impact / Impact des Chocs Exogènes
![Impact Analysis](img/impact_analysis.png)
> **[EN]** This scatter plot reveals two price regimes. The cluster on the right represents the "Crisis Mode" (High Prices). The **Red Dots** indicate Government Announcements, clearly correlated with higher call volumes regardless of price.
> <br>
> **[FR]** Ce nuage de points révèle deux régimes de prix. Le groupe de droite représente le "Mode Crise". Les **Points Rouges** (Annonces Gouv) sont clairement corrélés à des volumes d'appels élevés.

### 4. Forecast Accuracy (Zoom) / Précision du Modèle
![Forecast vs Actual](img/forecast_vs_actual.png)
> **[EN]** A 3-month zoom showing XGBoost predictions vs. Reality. The model successfully captures the weekly cycles and reacts sharply to spikes caused by external factors.
> <br>
> **[FR]** Zoom sur 3 mois montrant les prédictions XGBoost face à la réalité. Le modèle capture parfaitement les cycles hebdomadaires et réagit vivement aux pics causés par les facteurs externes.

### 5. What drives the calls? / Les Facteurs d'Influence
![Feature Importance](img/feature_importance.png)
> **[EN]**
> * **`lag_7` (Week-over-Week)** is the #1 predictor, confirming the strong weekly habit of B2B customers.
> * **`gov_announcement`** is the strongest external driver, validating the need for a hybrid model (Time Series + External Regressors).
>
> **[FR]**
> * **`lag_7` (J-7)** est le prédicteur n°1, confirmant l'habitude hebdomadaire forte des clients B2B.
> * **`gov_announcement`** est le facteur externe le plus puissant, validant le besoin d'un modèle hybride (Série Temporelle + Régresseurs Externes).


## 📂 Project Structure / Structure

```text
call-center-demand-prediction/
├── data/                  # Synthetic dataset (generated)
├── models/                # Serialized models (.pkl, .json)
├── src/                   # Source code
│   ├── data_generator.py  # Simulates B2B Energy context
│   ├── features.py        # Feature Engineering (Lags, Rolling means)
│   ├── train_prophet.py   # Facebook Prophet training
│   └── train_xgboost.py   # XGBoost training
├── main.py                # Pipeline orchestrator
└── requirements.txt       # Dependencies


