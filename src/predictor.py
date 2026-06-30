import mlflow
import mlflow.sklearn
import pandas as pd
from typing import Dict, Any, List
from rich.console import Console
from src.models import EmploymentTimeSeriesModel

console = Console()


class EmploymentPredictor:
    def __init__(self, experiment_name: str = "ADP_Employment_Forecast"):
        self.experiment_name = experiment_name
        mlflow.set_tracking_uri("sqlite:///mlruns/mlflow.db")

    def _get_latest_runs(self) -> Dict[str, str]:
        """
        Queries MLflow to locate the most recent successful run ID
        for every distinct series combination.
        """
        client = mlflow.tracking.MlflowClient()
        experiment = client.get_experiment_by_name(self.experiment_name)

        if not experiment:
            # Fallback check for our integration test experiment name if needed
            experiment = client.get_experiment_by_name("ADP_Integration_Test_Run")
            if not experiment:
                raise ValueError(
                    f"No experiment found under name '{self.experiment_name}'. Run the training pipeline first.")

        # Fetch all runs for the experiment sorted chronologically (newest first)
        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["attributes.start_time DESC"]
        )

        latest_runs = {}
        for run in runs:
            # Extract configuration metadata params logged during training
            category = run.data.params.get("category")
            target_col = run.data.params.get("target_column")

            if category and target_col:
                key = f"{category.strip()}=={target_col.strip()}"
                # Since runs are ordered newest first, only store the first instance we find
                if key not in latest_runs:
                    latest_runs[key] = run.info.run_id

        return latest_runs

    def generate_forecast_report(self, data_map: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
        """
        Orchestrates model extraction, inference feature alignment, forecast computation,
        and SHAP explanation harvesting into a clean structured tracking report payload.
        """
        console.print("[bold green]🔮 Initializing model matching engine & point forecasting...[/bold green]")

        try:
            latest_runs_map = self._get_latest_runs()
        except Exception as e:
            console.print(f"[bold red]❌ Failed to query MLflow backend tracking database: {e}[/bold red]")
            raise

        report = {
            "meta": {
                "total_series_forecasted": len(latest_runs_map)
            },
            "forecasts": {}
        }

        for series_key, run_id in latest_runs_map.items():
            category, target_column = series_key.split("==")

            # 1. Dynamically download/load the serialized XGBoost estimator artifact via MLflow
            # We target the 'model' path name string we defined inside trainer.py
            model_uri = f"runs:/{run_id}/model"
            try:
                loaded_estimator = mlflow.sklearn.load_model(model_uri)
            except Exception as e:
                console.print(
                    f"[bold yellow]⚠ Skipping series {series_key}. Failed to load artifact: {e}[/bold yellow]")
                continue

            # 2. Bind the active estimator to our TimeSeries wrapper to inherit feature logic
            ts_model = EmploymentTimeSeriesModel(
                category=category,
                target_column=target_column,
                estimator=loaded_estimator
            )

            # 3. Pull historical context dataframe to extract lagging variables
            df_historical = data_map[category]

            # Construct the single input row corresponding to the unprinted month window
            X_inference, _ = ts_model.prepare_features(df_historical, is_inference=True)

            # Fit our structural SHAP explainers on the historical feature map to calculate attributions
            X_history_context, _ = ts_model.prepare_features(df_historical, is_inference=False)
            ts_model.fit(X_history_context, df_historical[target_column].iloc[3:].reset_index(drop=True))

            # 4. Generate forecast metrics and explain variables
            point_prediction = ts_model.predict_next(X_inference)
            shap_attributions = ts_model.explain_prediction(X_inference)

            # Determine target months name strings for clean formatting downstream
            latest_recorded_date = df_historical["DateTime"].max()
            forecast_target_date = latest_recorded_date + pd.DateOffset(months=1)

            if category not in report["forecasts"]:
                report["forecasts"][category] = {}

            report["forecasts"][category][target_column] = {
                "latest_value": float(df_historical[target_column].iloc[-1]),
                "latest_date": latest_recorded_date.strftime("%Y-%m-%d"),
                "forecasted_value": point_prediction,
                "forecast_date": forecast_target_date.strftime("%Y-%m-%d"),
                "raw_features": X_inference.to_dict(orient="records")[0],
                "shap_explanations": shap_attributions
            }

            console.print(
                f"  [dim]• Forecasted:[/dim] [cyan]{category}[/cyan] → [bold]{target_column}[/bold]: {point_prediction:,.0f}")

        return report