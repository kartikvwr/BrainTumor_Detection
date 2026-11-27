import os
import hashlib
from pathlib import Path

import pandas as pd

# ============================================================
# DATASET DUPLICATE AUDIT
#
# Run this BEFORE creating the final train/validation/test split.
#
# This checks:
#   1. Exact duplicate files using MD5
#   2. Duplicate content with different filenames
#
# It does NOT claim to detect all near-duplicates.
# A perceptual-hash audit can be added later if needed.
# ============================================================

DATASET_PATH = Path("dataset")

CLASS_NAMES = {
    "glioma_tumor",
    "meningioma_tumor",
    "pituitary_tumor",
}

VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
}


def md5(filepath):

    digest = hashlib.md5()

    with open(filepath, "rb") as f:

        while True:

            chunk = f.read(1024 * 1024)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def main():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATASET_PATH}"
        )

    records = []

    for root, _, files in os.walk(DATASET_PATH):

        folder = os.path.basename(root)

        if folder not in CLASS_NAMES:
            continue

        for filename in files:

            path = Path(root) / filename

            if path.suffix.lower() not in VALID_EXTENSIONS:
                continue

            records.append({
                "filepath": str(path),
                "label": folder,
            })

    print(
        f"[INFO] Images scanned: {len(records)}"
    )

    rows = []

    for i, record in enumerate(records, start=1):

        if i % 250 == 0:
            print(
                f"[INFO] Hashed {i}/{len(records)}"
            )

        rows.append({
            **record,
            "md5": md5(record["filepath"]),
        })

    df = pd.DataFrame(rows)

    duplicates = (
        df[
            df.duplicated(
                subset=["md5"],
                keep=False,
            )
        ]
        .sort_values("md5")
        .reset_index(drop=True)
    )

    if len(duplicates) == 0:

        print(
            "\nRESULT: No exact duplicate image files found."
        )

        return

    print(
        f"\nRESULT: {len(duplicates)} images "
        "belong to duplicate-content groups."
    )

    print(
        duplicates[
            ["filepath", "label", "md5"]
        ].to_string(index=False)
    )

    duplicates.to_csv(
        "dataset_exact_duplicates.csv",
        index=False,
    )

    print(
        "\n[SAVED] dataset_exact_duplicates.csv"
    )

    # Report duplicate groups.
    groups = (
        duplicates
        .groupby("md5")
        .size()
        .sort_values(ascending=False)
    )

    print(
        "\nDuplicate group sizes:"
    )

    print(groups)


if __name__ == "__main__":
    main()
