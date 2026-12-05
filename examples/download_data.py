r"""Download the public series used by `fit_series.py` into `data/`.

    uv run python examples/download_data.py            # FRED DGS2
    uv run python examples/download_data.py french     # Kenneth French daily Mkt-RF

No API key is needed; the requests carry a generic User-Agent and nothing else.
`data/` is git-ignored: the repository ships no raw data.
"""

import sys

from levysim.data import fetch_dgs2, fetch_french

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "dgs2"
    print("wrote", {"dgs2": fetch_dgs2, "french": fetch_french}[which]())
