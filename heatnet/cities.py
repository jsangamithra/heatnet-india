"""Study cities and regions. Edit here only: every notebook reads this file."""

# Approximate city centres (lat, lon). The study box is centre +/- HALF_WIDTH_DEG.
CITIES = {
    "delhi":       {"lat": 28.61, "lon": 77.21, "climate": "dry"},
    "ahmedabad":   {"lat": 23.03, "lon": 72.58, "climate": "dry"},
    "mumbai":      {"lat": 19.08, "lon": 72.88, "climate": "coastal_humid"},
    "chennai":     {"lat": 13.08, "lon": 80.27, "climate": "coastal_humid"},
    "kolkata":     {"lat": 22.57, "lon": 88.36, "climate": "humid_east"},
    "bhubaneswar": {"lat": 20.30, "lon": 85.82, "climate": "humid_east"},
}
CLIMATE_IDS = {"dry": 0, "coastal_humid": 1, "humid_east": 2}

HALF_WIDTH_DEG = 0.30          # about 66 km x 66 km study box per city

# All-India box used for the coarse ERA5-Land stack (Stage A pre-training)
INDIA_BOX = {"west": 68.0, "east": 98.0, "south": 6.0, "north": 37.0}
ERA5_RES_DEG = 0.1

# Study period: pre-monsoon + early monsoon heat season
YEARS = list(range(2017, 2026))
MONTHS = [3, 4, 5, 6]
LOCAL_PEAK_UTC_HOUR = 9        # 09 UTC = 14:30 IST, close to daily peak heat

# Year-based split for gridded experiments (no leakage from the future)
TRAIN_YEARS = list(range(2017, 2024))
VAL_YEARS = [2024]
TEST_YEARS = [2025]


def city_bbox(name: str, half_width: float = HALF_WIDTH_DEG):
    c = CITIES[name]
    return {
        "west": c["lon"] - half_width, "east": c["lon"] + half_width,
        "south": c["lat"] - half_width, "north": c["lat"] + half_width,
    }


def utm_epsg(lon: float, lat: float) -> str:
    """EPSG code of the UTM zone containing the point (northern hemisphere)."""
    zone = int((lon + 180) // 6) + 1
    return f"EPSG:{32600 + zone if lat >= 0 else 32700 + zone}"
