import argparse
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from src.scraper import ADPScraper
from src.predictor import EmploymentPredictor

console = Console()


def run_cli(date_str: str):
    scraper = ADPScraper()

    # Ensure data is available
    try:
        data_map = scraper.load_local_report(date_str)
    except FileNotFoundError:
        console.print(f"[bold yellow]Data for {date_str} not found. Fetching from ADP...[/bold yellow]")
        scraper.fetch_monthly_report(date_str)
        data_map = scraper.load_local_report(date_str)

    # Initialize predictor (ensure experiment name matches your trainer!)
    # We will use the integration test name here since that's what we trained
    predictor = EmploymentPredictor(experiment_name="ADP_Integration_Test_Run")

    with console.status("[bold cyan]Compiling forecast report...[/bold cyan]"):
        report = predictor.generate_forecast_report(data_map)

    # Build the display table for National data
    console.print("\n")
    console.print(Panel("[bold white]ADP National Employment Forecast[/bold white]", expand=False, style="blue"))

    nat_data = report["forecasts"].get("national", {}).get("Private Employment")
    if nat_data:
        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("Metric")
        table.add_column("Value", justify="right")

        table.add_row(f"Latest Actual ({nat_data['latest_date']})", f"{nat_data['latest_value']:,.0f}")
        table.add_row(f"[bold green]Forecast ({nat_data['forecast_date']})[/bold green]",
                      f"[bold green]{nat_data['forecasted_value']:,.0f}[/bold green]")

        console.print(table)

        # Display SHAP explanations
        console.print("\n[bold underline]Why this prediction?[/bold underline] (Top Driving Factors)")
        # Sort SHAP values by absolute magnitude to show the most impactful ones first
        sorted_shap = sorted(nat_data["shap_explanations"].items(), key=lambda x: abs(x[1]), reverse=True)

        shap_table = Table(box=None, show_header=False)
        shap_table.add_column("Feature", style="cyan")
        shap_table.add_column("Impact", justify="right")

        for feature, impact in sorted_shap:
            color = "green" if impact > 0 else "red"
            shap_table.add_row(feature, f"[{color}]{impact:+,.0f}[/{color}]")

        console.print(shap_table)
    else:
        console.print("[bold red]National data not found in report.[/bold red]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ADP Employment CLI")
    parser.add_argument("--date", type=str, default="20260603", help="The print date to use for context (YYYYMMDD)")
    args = parser.parse_args()
    run_cli(args.date)