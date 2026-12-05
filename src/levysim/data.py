r"""Two daily series for fitting a diffusion and a jump-diffusion.

Nothing is shipped with the package. `fetch_*` download the public files into
`data/` (git-ignored) with a generic User-Agent and no API key; `load_*` read
them and return `(dates, increments)`.

- **FRED DGS2**, the 2-year US Treasury constant-maturity yield in percent,
  daily. `load_dgs2` drops the blank or "." entries FRED writes on holidays,
  then takes first differences, in basis points: $x_i = 100\,(y_i - y_{i-1})$.
  A change across a dropped holiday is therefore the change over two calendar
  days but is treated as one trading-day increment, $\Delta t = 1/252$ year.
- **Kenneth French data library**, daily `Mkt-RF`: the return of the whole US
  market in excess of the one-month bill rate (not the S&P 500), in percent.
  It is already a daily return, so there is nothing to difference.
"""

import csv
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS2"
FRENCH_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Research_Data_Factors_daily_CSV.zip"
)
USER_AGENT = "levysim-data-fetch/0.1"  # generic: no personal details in any request
DATA_DIR = Path(__file__).resolve().parents[2] / "data"

DT = 1.0 / 252.0  # one trading day, in years


def _download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def fetch_dgs2(path: Path = DATA_DIR / "dgs2_fred.csv") -> Path:
    """Download the whole DGS2 series from FRED (no API key needed)."""
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(_download(FRED_URL))
    return path


def fetch_french(path: Path = DATA_DIR / "french_daily.csv") -> Path:
    """Download the French daily three-factor file and unpack the CSV."""
    path.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(_download(FRENCH_URL))) as z:
        (name,) = z.namelist()
        path.write_bytes(z.read(name))
    return path


def load_dgs2(path: Path, start: str | None = None, end: str | None = None):
    """Daily changes of the 2-year yield in basis points.

    Returns `(dates, x)` with `dates` a `datetime64[D]` array (the later date of
    each change) and `x` a float array. `start` and `end` (ISO dates, inclusive)
    restrict the dates of the changes; the differencing is done first.
    """
    dates, levels = [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            value = row["DGS2"].strip()
            if value in ("", "."):
                continue
            dates.append(row["observation_date"])
            levels.append(float(value))
    dates = np.array(dates, dtype="datetime64[D]")[1:]
    x = 100.0 * np.diff(np.array(levels))
    return _window(dates, x, start, end)


def load_french(path: Path, start: str | None = None, end: str | None = None):
    """Daily `Mkt-RF` in percent, as `(dates, x)`."""
    dates, x = [], []
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if len(row) >= 5 and row[0].strip().isdigit() and len(row[0].strip()) == 8:
                d = row[0].strip()
                dates.append(f"{d[:4]}-{d[4:6]}-{d[6:]}")
                x.append(float(row[1]))
    return _window(np.array(dates, dtype="datetime64[D]"), np.array(x), start, end)


def _window(dates, x, start, end):
    keep = np.ones(len(dates), dtype=bool)
    if start is not None:
        keep &= dates >= np.datetime64(start)
    if end is not None:
        keep &= dates <= np.datetime64(end)
    return dates[keep], x[keep]
