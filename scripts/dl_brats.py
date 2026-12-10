"""Download BraTS only when credentials are supplied by the caller."""
import os
from kagglehub import dataset_download

if not os.environ.get("KAGGLE_USERNAME") or not os.environ.get("KAGGLE_KEY"):
    raise SystemExit("Set KAGGLE_USERNAME and KAGGLE_KEY in the environment before downloading.")

path = dataset_download("dschettler8845/brats-2021-task1")
print("DOWNLOADED_TO:", path)
