import os
import hashlib
from pathlib import Path
import pandas as pd

# Set in Colab:
# %env BT_DATASET_ROOT=/content/drive/MyDrive/btdataset
DATASET_ROOT = Path(
    os.environ.get("BT_DATASET_ROOT", "dataset")
)

CLASS_NAMES = {
    "glioma_tumor",
    "meningioma_tumor",
    "pituitary_tumor"
}

VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png"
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

    if not DATASET_ROOT.exists():
        raise FileNotFoundError(
            f"Dataset root not found: {DATASET_ROOT}"
        )

    records = []

    for root, _, files in os.walk(DATASET_ROOT):

        folder = os.path.basename(root)

        if folder not in CLASS_NAMES:
            continue

        for filename in files:

            path = Path(root) / filename

            if path.suffix.lower() not in VALID_EXTENSIONS:
                continue

            records.append({
                "filepath": str(path),
                "label": folder
            })

    print(
        f"[INFO] Target-class images scanned: {len(records)}"
    )

    rows = []

    for i, record in enumerate(records, start=1):

        if i % 250 == 0:
            print(f"[INFO] Hashed {i}/{len(records)}")

        rows.append({
            **record,
            "md5": md5(record["filepath"])
        })

    df = pd.DataFrame(rows)

    duplicates = (
        df[
            df.duplicated(
                subset=["md5"],
                keep=False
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
        index=False
    )

    print(
        "\n[SAVED] dataset_exact_duplicates.csv"
    )


if __name__ == "__main__":
    main()
