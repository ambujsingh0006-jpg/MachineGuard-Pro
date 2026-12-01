from pathlib import Path
from io import BytesIO
import zipfile
import urllib.request
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OFFICIAL = DATA_DIR / "ai4i2020.csv"
DEMO = DATA_DIR / "demo_synthetic.csv"
UCI_URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"


def load_dataset(prefer_official=True):
    """Prefer official UCI data; fall back transparently to bundled synthetic demo."""
    DATA_DIR.mkdir(exist_ok=True)
    if prefer_official and not OFFICIAL.exists():
        try:
            req = urllib.request.Request(UCI_URL, headers={"User-Agent": "MachineGuardPro/1.0"})
            with urllib.request.urlopen(req, timeout=12) as response:
                payload = response.read()
            with zipfile.ZipFile(BytesIO(payload)) as archive:
                csv_name = next(name for name in archive.namelist() if name.lower().endswith("ai4i2020.csv"))
                OFFICIAL.write_bytes(archive.read(csv_name))
        except Exception:
            pass
    if OFFICIAL.exists():
        return pd.read_csv(OFFICIAL), "Official UCI AI4I 2020 dataset", True
    return pd.read_csv(DEMO), "Bundled synthetic demo dataset (not official UCI data)", False


def validate_dataset(df):
    required = ["Type", "Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]", "Machine failure"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Dataset is missing required columns: " + ", ".join(missing))
    if df["Machine failure"].isna().any():
        raise ValueError("Target column 'Machine failure' contains missing values.")
    return df
