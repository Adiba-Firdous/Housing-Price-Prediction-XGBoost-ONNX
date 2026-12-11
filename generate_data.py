"""Generate the deterministic synthetic housing dataset bundled with this project."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "housing.csv"

def generate(n=2400, seed=42):
    rng = np.random.default_rng(seed)
    area = rng.integers(450, 4200, n)
    bedrooms = np.clip(np.round(area / 650 + rng.normal(0, 0.8, n)), 1, 6).astype(int)
    bathrooms = np.clip(np.round(bedrooms * 0.65 + rng.normal(0, 0.5, n), 1), 1, 4)
    age = rng.integers(0, 65, n)
    distance = np.round(rng.uniform(0.5, 35, n), 2)
    school = np.round(rng.uniform(1, 10, n), 1)
    crime = np.round(rng.gamma(1.8, 1.2, n), 2)
    garage = rng.integers(0, 3, n)
    neighborhood = np.round(rng.uniform(1, 10, n), 1)
    garden = rng.integers(0, 2, n)
    price = (55000 + area*185 + bedrooms*12500 + bathrooms*18000 - age*950
             - distance*1700 + school*7200 - crime*3100 + garage*9500
             + neighborhood*11500 + garden*14500 + rng.normal(0, 32000, n))
    price = np.maximum(price, 45000).round(0).astype(int)
    return pd.DataFrame({
        "area_sqft": area, "bedrooms": bedrooms, "bathrooms": bathrooms,
        "age_years": age, "distance_to_city_km": distance,
        "school_rating": school, "crime_rate_index": crime,
        "garage_spaces": garage, "neighborhood_quality": neighborhood,
        "has_garden": garden, "price_usd": price,
    })

if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    generate().to_csv(OUT, index=False)
    print(f"Created {OUT}")
