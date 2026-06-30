from src.scraper import ADPScraper
from src.predictor import EmploymentPredictor


def test_inference_generation():
    print("=== Starting Operational Predictor Suite Integration Test ===")

    # 1. Load active data maps
    scraper = ADPScraper()
    test_date = "20260603"
    data_map = scraper.load_local_report(test_date)

    # 2. Instantiate our predictor engine pointing to our test runs experiment
    predictor = EmploymentPredictor(experiment_name="ADP_Integration_Test_Run")

    # 3. Compile the comprehensive forecast report
    report = predictor.generate_forecast_report(data_map)

    # 4. Inspect an entry from our National series data layout to check calculations
    print("\n=== Sampling Compiled Output Payload (National Level) ===")
    national_predictions = report["forecasts"].get("national", {})

    for series_name, metrics in national_predictions.items():
        print(f"\nSeries Topic: {series_name}")
        print(f"  - Context Cutoff Month: {metrics['latest_date']} (Value: {metrics['latest_value']:,.0f})")
        print(
            f"  - Forecasted Target Month: {metrics['forecast_date']} (Predicted: {metrics['forecasted_value']:,.0f})")
        print("  - SHAP Structural Vector Weights Driving this Prediction:")
        for feature, attribution in metrics["shap_explanations"].items():
            print(f"    • {feature}: {attribution:.2f}")

    print("\n=== Operational Predictor Suite Integration Test Passed ===")


if __name__ == "__main__":
    test_inference_generation()