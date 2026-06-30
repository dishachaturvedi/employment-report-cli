import mlflow
import mlflow.sklearn
import pandas as pd
from pathlib import Path
from typing import Dict, List
from xgboost import XGBRegressor
from rich.console import Console
from src.models import EmploymentTimeSeriesModel

console = Console()


class PipelineTrainer:
    def __init__(self, experiment_name: str = "ADP_Employment_Forecast"):
        self.experiment_name = experiment_name

        # Ensure the directory exists before initializing SQLite
        Path("mlruns").mkdir(parents=True, exist_ok=True)

        # Configure MLFlow local tracking to use SQLite backend
        mlflow.set_tracking_uri("sqlite:///mlruns/mlflow.db")
        mlflow.set_experiment(self.experiment_name)

    def generate_model_matrix(self, data_map: Dict[str, pd.DataFrame]) -> List[EmploymentTimeSeriesModel]:
        """
        Dynamically scans all DataFrames to build a model suite for every single
        target variable across National, Industry, Size, and Region categories.
        """
        model_matrix = []

        for category, df in data_map.items():
            # Every column that isn't our index date is a target column to predict
            target_columns = [col for col in df.columns if col != "DateTime"]

            for target_col in target_columns:
                # Utilizing XGBoost Regressor as our primary high-performance baseline
                estimator = XGBRegressor(
                    n_estimators=40,
                    max_depth=4,
                    learning_rate=0.1,
                    random_state=42
                )

                ts_model = EmploymentTimeSeriesModel(
                    category=category,
                    target_column=target_col,
                    estimator=estimator
                )
                model_matrix.append(ts_model)

        return model_matrix

    def run_training_pipeline(self, data_map: Dict[str, pd.DataFrame]) -> List[EmploymentTimeSeriesModel]:
        """
        Orchestrates feature calculation, training, metrics evaluation, and
        logs everything directly into MLFlow tracking runs.
        """
        models_to_train = self.generate_model_matrix(data_map)
        console.print(
            f"[bold green]🚀 Initializing training pipeline for {len(models_to_train)} target models...[/bold green]")

        trained_models = []

        for model in models_to_train:
            run_name = f"{model.category}__{model.target_column.replace(' ', '_')}"

            # Extract training matrices for this specific category and series
            df = data_map[model.category]
            X, y = model.prepare_features(df, is_inference=False)

            # Open an explicit MLFlow run context
            with mlflow.start_run(run_name=run_name):
                # 1. Log metadata parameters
                mlflow.log_param("category", model.category)
                mlflow.log_param("target_column", model.target_column)
                mlflow.log_param("estimator_type", type(model.estimator).__name__)
                mlflow.log_param("feature_count", X.shape[1])

                # 2. Fit the model and extract performance statistics
                metrics = model.fit(X, y)

                # 3. Log calculated performance metrics
                for metric_name, val in metrics.items():
                    mlflow.log_metric(metric_name, val)

                # 4. Log the model artifact itself with a signature schema
                mlflow.sklearn.log_model(
                    sk_model=model.estimator,
                    name="model",
                    # Explicitly whitelist XGBoost classes for the skops security backend
                    skops_trusted_types=["xgboost.core.Booster", "xgboost.sklearn.XGBRegressor"]
                )

                console.print(
                    f"  [dim]• Trained & Logged:[/dim] [cyan]{model.category}[/cyan] → [bold]{model.target_column}[/bold] | MAPE: {metrics['train_mape']:.4f}%")
                trained_models.append(model)

        console.print("[bold green]✔ All models trained and logged to MLFlow successfully![/bold green]")
        return trained_models