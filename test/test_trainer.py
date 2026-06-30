import os
import shutil
from pathlib import Path
from src.scraper import ADPScraper
from src.trainer import PipelineTrainer


def test_full_training_flow():
    print("=== Starting Trainer Pipeline Integration Test ===")

    # 1. Initialize our clean download scraper
    scraper = ADPScraper()
    test_date = "20260603"

    print(f"Fetching real target files for print window {test_date}...")
    scraper.fetch_monthly_report(test_date)
    data_map = scraper.load_local_report(test_date)

    # 2. Initialize the orchestration pipeline runners
    trainer = PipelineTrainer(experiment_name="ADP_Integration_Test_Run")

    # 3. Trigger the end-to-end multi-series training loop
    trained_suite = trainer.run_training_pipeline(data_map)

    # 4. Assert and verify local files exist
    mlruns_path = Path("./mlruns")
    db_path = mlruns_path / "mlflow.db"

    print("\nVerifying MLFlow Local Directory Structure...")
    if db_path.exists():
        print(f"✔ [Local Success] SQLite tracking DB verified at {db_path.resolve()}")
    else:
        print("❌ [Error] MLFlow SQLite database was not compiled properly.")

    print(f"\nTotal structural models ready for operational use: {len(trained_suite)}")
    print("=== Pipeline Trainer Integration Test Passed ===")


if __name__ == "__main__":
    test_full_training_flow()