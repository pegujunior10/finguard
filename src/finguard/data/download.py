"""Download the Kaggle datasets.

Needs a Kaggle API token: kaggle.com > Settings > Create New Token, then save
kaggle.json to %USERPROFILE%\\.kaggle\\ (Windows) or ~/.kaggle/ (Mac/Linux).
For competitions (IEEE-CIS, Home Credit) you must also click "Join competition"
on the Kaggle website once.

Usage:  python -m finguard.data.download ulb ieee home_credit
"""
from __future__ import annotations

import subprocess
import sys
import zipfile

from finguard.config import load_config

DATASETS = {
    "ulb": ["kaggle", "datasets", "download", "-d", "mlg-ulb/creditcardfraud"],
    "ieee": ["kaggle", "competitions", "download", "-c", "ieee-fraud-detection"],
    "home_credit": ["kaggle", "competitions", "download", "-c", "home-credit-default-risk"],
}


def download(name: str) -> None:
    raw = load_config()["paths"]["raw"] / name
    raw.mkdir(parents=True, exist_ok=True)
    subprocess.run([*DATASETS[name], "-p", str(raw)], check=True)
    for z in raw.glob("*.zip"):
        with zipfile.ZipFile(z) as zf:
            zf.extractall(raw)
        z.unlink()
    print(f"{name}: files in {raw}")


if __name__ == "__main__":
    for arg in sys.argv[1:] or ["ulb"]:
        download(arg)
