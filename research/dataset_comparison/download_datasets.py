"""
Downloads the public PCOS datasets compared in this study into ./data/.

Run from the repository root:
    python research/dataset_comparison/download_datasets.py

The Kerala dataset is already in the repo (data/raw/), so it is not
downloaded again. The downloaded files are not committed because their
licences are not stated by their uploaders; keep them local.
"""
import io
import os
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

KAGGLE = {
    # real data
    "india_survey": "sahilkoli04/pcos2023",
    # synthetic / augmented, comparison only
    "synthetic_rule_based": "samikshadalvi/pcos-diagnosis-dataset",
    "synthetic_clinical_468": "michaelmendiolasy/pcos-clinical-dataset",
    "augmented_kerala_2000": "cm037divya/pcos-dataset",
}
FIGSHARE = {
    # Pakistan case-control study (DENND1A SNPs), 320 women
    "pakistan_case_control": "https://ndownloader.figshare.com/files/45281002",
}


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "pcos-dataset-comparison"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def main():
    os.makedirs(DATA, exist_ok=True)
    for name, slug in KAGGLE.items():
        out = os.path.join(DATA, name)
        os.makedirs(out, exist_ok=True)
        blob = fetch(f"https://www.kaggle.com/api/v1/datasets/download/{slug}")
        zipfile.ZipFile(io.BytesIO(blob)).extractall(out)
        print(f"[OK] {name} <- kaggle:{slug}")
    for name, url in FIGSHARE.items():
        out = os.path.join(DATA, name)
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "PCOS data.xlsx"), "wb") as f:
            f.write(fetch(url))
        print(f"[OK] {name} <- {url}")


if __name__ == "__main__":
    main()
