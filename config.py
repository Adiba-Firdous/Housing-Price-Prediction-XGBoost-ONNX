from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "housing.csv"
TARGET = "price_usd"
FEATURES = [
    "area_sqft", "bedrooms", "bathrooms", "age_years",
    "distance_to_city_km", "school_rating", "crime_rate_index",
    "garage_spaces", "neighborhood_quality", "has_garden",
]
OUTPUT_DIR = ROOT_DIR / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"
PLOT_DIR = OUTPUT_DIR / "plots"
REPORT_DIR = ROOT_DIR / "reports"
RANDOM_STATE = 42
