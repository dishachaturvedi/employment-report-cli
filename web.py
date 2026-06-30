import streamlit as st
import pandas as pd
from src.scraper import ADPScraper
from src.predictor import EmploymentPredictor

st.set_page_config(page_title="ADP Forecast", layout="wide")


@st.cache_data
def load_and_predict(date_str: str):
    scraper = ADPScraper()
    try:
        data_map = scraper.load_local_report(date_str)
    except FileNotFoundError:
        scraper.fetch_monthly_report(date_str)
        data_map = scraper.load_local_report(date_str)

    predictor = EmploymentPredictor(experiment_name="ADP_Integration_Test_Run")
    report = predictor.generate_forecast_report(data_map)
    return report


st.title("📈 ADP Employment Report Forecaster")
st.markdown("Forecasts and explainability for the U.S. Private Employment numbers.")

# Sidebar for controls
date_str = st.sidebar.text_input("Report Context Date (YYYYMMDD)", value="20260603")

# 1. When the button is clicked, generate the report and save it to session state
if st.sidebar.button("Generate Forecast"):
    with st.spinner("Fetching data and generating forecasts..."):
        report = load_and_predict(date_str)
        st.session_state["forecast_report"] = report

# 2. Check if the report exists in session state (so it persists across re-runs)
if "forecast_report" in st.session_state:
    report = st.session_state["forecast_report"]

    # --- National Forecast Section ---
    st.header("🇺🇸 National Private Employment")
    nat_data = report["forecasts"].get("national", {}).get("Private Employment")

    if nat_data:
        col1, col2, col3 = st.columns(3)
        col1.metric(f"Latest Actual ({nat_data['latest_date']})", f"{nat_data['latest_value']:,.0f}")
        col2.metric(
            f"Forecast ({nat_data['forecast_date']})",
            f"{nat_data['forecasted_value']:,.0f}",
            f"{nat_data['forecasted_value'] - nat_data['latest_value']:,.0f} MoM"
        )

        # SHAP Bar Chart
        st.subheader("Forecast Drivers (SHAP Values)")
        shap_df = pd.DataFrame(
            list(nat_data["shap_explanations"].items()),
            columns=["Feature", "Impact"]
        ).sort_values("Impact", ascending=True)

        st.bar_chart(shap_df.set_index("Feature"))

    # --- Sub-Category Exploration ---
    st.divider()
    st.header("📊 Category Breakdown")
    category = st.selectbox("Select Category", ["industry", "establishment_size", "region"])

    if category in report["forecasts"]:
        cat_data = report["forecasts"][category]

        # Convert nested dictionary to a flat dataframe for the table
        rows = []
        for target, metrics in cat_data.items():
            rows.append({
                "Sector/Region": target,
                "Latest Actual": metrics["latest_value"],
                "Forecast": metrics["forecasted_value"],
                "MoM Change": metrics["forecasted_value"] - metrics["latest_value"]
            })

        df_display = pd.DataFrame(rows).sort_values("Forecast", ascending=False)

        # 3. Fixed the deprecation warning by removing `use_container_width`
        # Streamlit defaults to stretching the dataframe nicely anyway!
        st.dataframe(df_display, hide_index=True)

else:
    # Give the user a prompt when the page first loads
    st.info("👈 Enter a target context date and click 'Generate Forecast' in the sidebar to begin.")