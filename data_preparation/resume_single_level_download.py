import re
from argparse import Namespace
from datetime import timedelta
from pathlib import Path

import pandas as pd

import config
import step2_single_level_download as downloader


def find_last_downloaded_date():
    root = Path(config.DATA_DIR) / "single_level_1.5"
    root.mkdir(parents=True, exist_ok=True)
    dates = []
    for item in root.glob("era5_single_full_1.5deg_*.zarr"):
        match = re.search(r"(\d{8})", item.name)
        if match:
            dates.append(pd.Timestamp(match.group(1)))
    return max(dates) if dates else None


def main():
    last_date = find_last_downloaded_date()
    if last_date is None:
        start_date = pd.Timestamp("1979-01-01")
    else:
        start_date = last_date + timedelta(days=1)

    end_date = pd.Timestamp("2018-12-31")

    if start_date > end_date:
        print("single_level_1.5 download already complete through 2018-12-31")
        return

    print(f"Resuming single-level download from {start_date.date()} to {end_date.date()}")
    args = Namespace(
        start_date=start_date.strftime("%Y-%m-%d"),
        end_date=end_date.strftime("%Y-%m-%d"),
    )
    downloader.main(args)


if __name__ == "__main__":
    main()
