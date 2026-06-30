import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from src.models import EmploymentTimeSeriesModel


def run_model_smoke_test():
    print("=== Starting Models.py Smoke Test ===")

    # 1. Create mock time-series data (24 months of steady growth + seasonality)
    dates = pd.date_range(start="2024-01-01", periods=24, freq="MS")
    base_employment = 100_000_000

    # Generate an upward trend with a minor summer hiring bump (month 6, 7)
    employment_values = []
    for i, dt in enumerate(dates):
        trend = i * 150_000
        seasonality = 300_000 if dt.month in [6, 7] else 0
        noise = np.random.normal(0, 25_000)
        employment_values.append(base_employment + trend + seasonality + noise)

    mock_df = pd.DataFrame({
        "DateTime": dates,
        "Private Employment": employment_values
    })

    print(f"Generated {len(mock_df)} months of mock data.")
    print(
        f"Latest actual month: {mock_df['DateTime'].iloc[-1].strftime('%Y-%m-%d')} | Value: {mock_df['Private Employment'].iloc[-1]:,.0f}")

    # 2. Instantiate the model wrapper using a basic RandomForestRegressor
    # (RandomForest is used here as a clean tree baseline for TreeExplainer)
    estimator = RandomForestRegressor(n_estimators=10, random_state=42)
    model = EmploymentTimeSeriesModel(
        category="national",
        target_column="Private Employment",
        estimator=estimator
    )

    # 3. Test Feature Preparation (Historical Training Sets)
    X, y = model.prepare_features(mock_df, is_inference=False)
    print(f"\n✔ Feature Preparation (Train) Success. Shape: {X.shape}")
    print("Features generated:", model.feature_names)
    print("Sample feature row:\n", X.head(1))

    # 4. Test Model Fitting & Metrics Calculation
    print("\nTraining model...")
    metrics = model.fit(X, y)
    print(f"✔ Model Fitting Success.")
    print(
        f"Metrics: MAE={metrics['train_mae']:,.2f} | RMSE={metrics['train_rmse']:,.2f} | MAPE={metrics['train_mape']:.4f}%")

    # 5. Test Inference Feature Construction
    X_next, _ = model.prepare_features(mock_df, is_inference=True)
    print(f"\n✔ Feature Preparation (Inference) Success.")
    print("Inference feature row:\n", X_next)

    # 6. Test Point Prediction for the Next Month
    next_pred = model.predict_next(X_next)
    print(f"\n✔ Forecast Generation Success.")
    print(f"Predicted Value for next month: {next_pred:,.0f}")

    # 7. Test SHAP Explanations (The 'Why')
    print("\nCalculating SHAP attributions...")
    attributions = model.explain_prediction(X_next)
    print(f"✔ SHAP Calculation Success.")
    print("Feature Contributions to this forecast:")
    for feature, weight in attributions.items():
        print(f"  - {feature}: {weight:.2f}")

    print("\n=== Models.py Smoke Test Passed Successfully ===")


if __name__ == "__main__":
    run_model_smoke_test()