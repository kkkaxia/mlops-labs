"""California Housing for lab 2, downloaded from its public copy and checked, so no private storage is needed.

python -m mlopslab.housing
"""

from __future__ import annotations

import hashlib
import io
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from mlopslab.data import ROOT

URL = "https://ndownloader.figshare.com/files/5976036"  # the copy that scikit-learn uses
SHA256 = "aaa5c9a6afe2225cc2aed2723682ae403280c4a3695a2ddda4ffb5d8215ea681"
FILE_MD5 = "ca5b757f0729c68d74d05bf9d9ca8486"  # written in housing.csv.dvc on 27 November 2026
TABLE = ROOT / "data" / "housing.csv"
TARGET = "MedHouseVal"


def download(attempts: int = 3) -> bytes:
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(URL, timeout=60) as answer:
                archive = answer.read()
            break
        except OSError:
            if attempt == attempts:
                raise
            time.sleep(5 * attempt)
    if hashlib.sha256(archive).hexdigest() != SHA256:
        raise ValueError(f"{URL} is not the expected file")
    return archive


def to_csv(archive: bytes) -> bytes:
    """The table in the form used in class: rooms and people per household, prices in 100 000 dollars."""
    with tarfile.open(fileobj=io.BytesIO(archive)) as files:
        rows = np.loadtxt(files.extractfile("CaliforniaHousing/cal_housing.data"), delimiter=",")
    longitude, latitude, age, rooms, bedrooms, people, households, income, price = rows.T
    table = pd.DataFrame(
        {
            "MedInc": income,
            "HouseAge": age,
            "AveRooms": rooms / households,
            "AveBedrms": bedrooms / households,
            "Population": people,
            "AveOccup": people / households,
            "Latitude": latitude,
            "Longitude": longitude,
            TARGET: price / 100_000,
        }
    )
    return table.to_csv(index=False, lineterminator="\n").encode()


def fetch(path: Path = TABLE) -> Path:
    """Path to the table; downloads it when it is missing or damaged."""
    if not path.exists() or hashlib.md5(path.read_bytes()).hexdigest() != FILE_MD5:
        content = to_csv(download())
        if hashlib.md5(content).hexdigest() != FILE_MD5:
            raise ValueError("The table differs from the one that was put under DVC in class")
        path.write_bytes(content)
    return path


def read() -> tuple[pd.DataFrame, pd.Series]:
    table = pd.read_csv(fetch())
    return table.drop(columns=TARGET), table[TARGET]


if __name__ == "__main__":
    print(f"{fetch()}\nmd5 {FILE_MD5}, the same as in housing.csv.dvc from class")
