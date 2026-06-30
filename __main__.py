import sys
import subprocess
from cli import run_cli
from src.scraper import ADPScraper
from src.trainer import PipelineTrainer


def run_training(date_str: str):
    print(f"Fetching data for {date_str}...")
    scraper = ADPScraper()
    scraper.fetch_monthly_report(date_str)
    data_map = scraper.load_local_report(date_str)

    print("Starting MLflow training pipeline...")
    # Using the same experiment name expected by the predictor
    trainer = PipelineTrainer(experiment_name="ADP_Integration_Test_Run")
    trainer.run_training_pipeline(data_map)
    print("\n[✔] Training complete! You can now run the CLI or Web UI.")


def main():
    # Default to CLI if no arguments are provided
    command = sys.argv[1].lower() if len(sys.argv) > 1 else "cli"

    if command == "train":
        print("Launching Training Engine...")
        run_training("20260603")

    elif command == "web":
        print("Launching Streamlit Web UI...")
        subprocess.run([sys.executable, "-m", "streamlit", "run", "web.py"])

    elif command == "cli":
        print("Launching Terminal CLI...")
        run_cli(date_str="20260603")

    else:
        print("Usage: python . [train | cli | web]")


if __name__ == "__main__":
    main()