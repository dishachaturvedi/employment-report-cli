import pandas as pd
import requests
from pathlib import Path
from typing import Dict
from rich.console import Console

# Rich console for clean CLI output
console = Console()


class ADPScraper:
    BASE_URL = "https://adpemploymentreport.com/artifacts/us_ner"
    FILES = {
        "national": "line_national.csv",
        "industry": "line_industry.csv",
        "establishment_size": "line_firmsize.csv",
        "region": "line_region.csv"
    }

    def __init__(self, data_dir: str = "data/raw"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def fetch_monthly_report(self, print_date: str) -> Dict[str, Path]:
        """
        Downloads all 4 CSV files for a given print date (format: YYYYMMDD).
        Saves them locally and returns a mapping of categories to their file paths.
        """
        target_dir = self.data_dir / print_date
        target_dir.mkdir(parents=True, exist_ok=True)

        downloaded_files = {}

        with console.status(f"[bold cyan]Fetching ADP data for {print_date}...") as status:
            for category, filename in self.FILES.items():
                file_path = target_dir / filename
                downloaded_files[category] = file_path

                # Caching: Skip download if the file already exists locally
                if file_path.exists():
                    console.print(f"[dim]Cached file found for {category}: {filename}[/dim]")
                    continue

                url = f"{self.BASE_URL}/{print_date}/{filename}"

                try:
                    response = requests.get(url, timeout=10)
                    response.raise_for_status()  # Raise an error for bad status codes

                    with open(file_path, "wb") as f:
                        f.write(response.content)
                    console.print(f"[green]✔ Downloaded {category} data[/green]")

                except requests.exceptions.RequestException as e:
                    console.print(f"[bold red]✖ Failed to download {category} data from {url}: {e}[/bold red]")
                    raise

        return downloaded_files

    def _read_and_clean_csv(self, file_path: Path) -> pd.DataFrame:
        """
        Safely and simply reads the clean CSV, parses the date, and standardizes
        the time column name to 'DateTime' to match our design.
        """
        # Read directly using the standard 'date' column
        df = pd.read_csv(file_path, parse_dates=['date'])

        # Rename 'date' to 'DateTime' to match our design blueprint
        df = df.rename(columns={'date': 'DateTime'})

        # Clean column names (strip trailing/leading whitespace)
        df.columns = df.columns.str.strip()

        # Sort chronologically to ensure time-series integrity
        df = df.sort_values('DateTime').reset_index(drop=True)

        return df

    def load_local_report(self, print_date: str) -> Dict[str, pd.DataFrame]:
        """
        Loads the cached CSV files from disk into memory as Pandas DataFrames.
        """
        target_dir = self.data_dir / print_date

        if not target_dir.exists():
            raise FileNotFoundError(
                f"Data directory for print date {print_date} does not exist. Please run fetch_monthly_report first.")

        data_frames = {}
        for category, filename in self.FILES.items():
            file_path = target_dir / filename
            if file_path.exists():
                data_frames[category] = self._read_and_clean_csv(file_path)
            else:
                console.print(f"[bold yellow]⚠ Warning: Missing file {filename} in {target_dir}[/bold yellow]")

        return data_frames