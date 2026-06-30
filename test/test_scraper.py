from src.scraper import ADPScraper

if __name__ == "__main__":
    scraper = ADPScraper()

    # Using the date from your discovered endpoint
    test_date = "20260603"

    # 1. Fetch the data
    scraper.fetch_monthly_report(test_date)

    # 2. Load the data into memory
    dfs = scraper.load_local_report(test_date)

    # 3. Print a sample to verify it's clean
    print("\n--- Industry Data Sample ---")
    print(dfs["industry"].head())
    print("\nData Types:")
    print(dfs["industry"].dtypes)