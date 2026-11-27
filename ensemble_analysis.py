import os
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)

from statsmodels.stats.contingency_tables import mcnemar

# ============================================================
# ENSEMBLE + DISAGREEMENT + MCNEMAR
#
# Development-stage analysis:
#   ResNet50 + EfficientNetB2-CBAM
#
# IMPORTANT:
# The weight sweep below is for model selection on the
# development/validation set. For the final paper, freeze the
# chosen weight and repeat the exact analysis on a previously
# untouched locked test set.
# ============================================================

CLASS_NAMES = sorted([
    "glioma_tumor",
    "meningioma_tumor",
    "pituitary_tumor",
])

RESNET_PROB = "resnet50_val_probabilities.npy"
EFFNET_PROB = "efficientnet_cbam_val_probabilities.npy"
TRUE_LABELS = "resnet50_val_true.npy"
INDEX_FILE = "efficientnet_cbam_val_index.csv"

OUTPUT_CSV = "ensemble_weight_sweep.csv"
OUTPUT_SUMMARY = "ensemble_analysis_summary.txt"


def evaluate_predictions(y_true, y_pred):

    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        )
    )

    return {
        "accuracy": accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
    }


def main():

    for path in [
        RESNET_PROB,
        EFFNET_PROB,
        TRUE_LABELS,
        INDEX_FILE,
    ]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing {path}. Run the preceding scripts first."
            )

    resnet_prob = np.load(
        RESNET_PROB
    )

    effnet_prob = np.load(
        EFFNET_PROB
    )

    y_true = np.load(
        TRUE_LABELS
    )

    val_index = pd.read_csv(
        INDEX_FILE
    )

    if not (
        len(resnet_prob)
        == len(effnet_prob)
        == len(y_true)
        == len(val_index)
    ):
        raise RuntimeError(
            "Prediction arrays and validation index have "
            "different lengths."
        )

    # --------------------------------------------------------
    # Individual model results
    # --------------------------------------------------------

    resnet_pred = np.argmax(
        resnet_prob,
        axis=1,
    )

    effnet_pred = np.argmax(
        effnet_prob,
        axis=1,
    )

    resnet_metrics = evaluate_predictions(
        y_true,
        resnet_pred,
    )

    effnet_metrics = evaluate_predictions(
        y_true,
        effnet_pred,
    )

    # --------------------------------------------------------
    # Disagreement
    # --------------------------------------------------------

    disagreement = (
        resnet_pred != effnet_pred
    )

    disagreement_count = int(
        np.sum(disagreement)
    )

    resnet_correct_on_disagreement = int(
        np.sum(
            disagreement
            & (resnet_pred == y_true)
        )
    )

    effnet_correct_on_disagreement = int(
        np.sum(
            disagreement
            & (effnet_pred == y_true)
        )
    )

    print("\n========================================")
    print("INDIVIDUAL MODEL RESULTS")
    print("========================================")

    print(
        f"ResNet50 accuracy: "
        f"{resnet_metrics['accuracy'] * 100:.2f}%"
    )

    print(
        f"EfficientNetB2-CBAM accuracy: "
        f"{effnet_metrics['accuracy'] * 100:.2f}%"
    )

    print("\n========================================")
    print("BACKBONE DISAGREEMENT")
    print("========================================")

    print(
        f"Disagreement count: {disagreement_count}"
    )

    print(
        "ResNet correct on disagreement:",
        resnet_correct_on_disagreement,
    )

    print(
        "EfficientNet correct on disagreement:",
        effnet_correct_on_disagreement,
    )

    # --------------------------------------------------------
    # Weight sweep
    # --------------------------------------------------------

    rows = []

    best_weight = None
    best_accuracy = -1

    for resnet_weight in np.linspace(
        0.0,
        1.0,
        101,
    ):

        ensemble_prob = (
            resnet_weight * resnet_prob
            + (1.0 - resnet_weight) * effnet_prob
        )

        ensemble_pred = np.argmax(
            ensemble_prob,
            axis=1,
        )

        metrics = evaluate_predictions(
            y_true,
            ensemble_pred,
        )

        rows.append({
            "resnet_weight": resnet_weight,
            "efficientnet_weight": 1.0 - resnet_weight,
            **metrics,
        })

        if (
            metrics["accuracy"] > best_accuracy
            or (
                metrics["accuracy"] == best_accuracy
                and metrics["macro_f1"]
                > next(
                    (
                        r["macro_f1"]
                        for r in rows[:-1]
                        if r["accuracy"] == best_accuracy
                    ),
                    -1,
                )
            )
        ):
            best_accuracy = metrics["accuracy"]
            best_weight = resnet_weight

    sweep_df = pd.DataFrame(rows)

    sweep_df.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    # --------------------------------------------------------
    # Final development ensemble using best validation weight
    # --------------------------------------------------------

    final_resnet_weight = best_weight
    final_effnet_weight = 1.0 - best_weight

    final_prob = (
        final_resnet_weight * resnet_prob
        + final_effnet_weight * effnet_prob
    )

    final_pred = np.argmax(
        final_prob,
        axis=1,
    )

    final_metrics = evaluate_predictions(
        y_true,
        final_pred,
    )

    # --------------------------------------------------------
    # Correct / incorrect paired outcomes
    # --------------------------------------------------------

    resnet_correct = (
        resnet_pred == y_true
    )

    ensemble_correct = (
        final_pred == y_true
    )

    # 2x2 table:
    #
    #                 Ensemble correct   Ensemble wrong
    # ResNet correct        a                  b
    # ResNet wrong          c                  d
    #
    table = np.array([
        [
            np.sum(
                resnet_correct
                & ensemble_correct
            ),
            np.sum(
                resnet_correct
                & ~ensemble_correct
            ),
        ],
        [
            np.sum(
                ~resnet_correct
                & ensemble_correct
            ),
            np.sum(
                ~resnet_correct
                & ~ensemble_correct
            ),
        ],
    ])

    # McNemar's test is based on the discordant cells b/c.
    result = mcnemar(
        table,
        exact=False,
        correction=True,
    )

    # --------------------------------------------------------
    # Ensemble correction analysis
    # --------------------------------------------------------

    corrected_by_ensemble = (
        (~resnet_correct)
        & ensemble_correct
    )

    hurt_by_ensemble = (
        resnet_correct
        & (~ensemble_correct)
    )

    correction_count = int(
        np.sum(corrected_by_ensemble)
    )

    hurt_count = int(
        np.sum(hurt_by_ensemble)
    )

    # --------------------------------------------------------
    # Print
    # --------------------------------------------------------

    print("\n========================================")
    print("BEST ENSEMBLE")
    print("========================================")

    print(
        f"ResNet weight: "
        f"{final_resnet_weight:.2f}"
    )

    print(
        f"EfficientNet weight: "
        f"{final_effnet_weight:.2f}"
    )

    print(
        f"Ensemble accuracy: "
        f"{final_metrics['accuracy'] * 100:.2f}%"
    )

    print(
        f"Ensemble macro F1: "
        f"{final_metrics['macro_f1'] * 100:.2f}%"
    )

    print("\nClassification Report:\n")

    print(
        classification_report(
            y_true,
            final_pred,
            target_names=CLASS_NAMES,
            digits=4,
        )
    )

    print("Confusion matrix:")

    print(
        confusion_matrix(
            y_true,
            final_pred,
        )
    )

    print("\n========================================")
    print("ENSEMBLE CORRECTION ANALYSIS")
    print("========================================")

    print(
        "Errors corrected by ensemble:",
        correction_count,
    )

    print(
        "Previously-correct predictions made wrong:",
        hurt_count,
    )

    print("\nPaired outcome table:")
    print(table)

    print("\n========================================")
    print("MCNEMAR'S TEST")
    print("========================================")

    print(
        f"Statistic: {result.statistic}"
    )

    print(
        f"p-value: {result.pvalue:.6g}"
    )

    if result.pvalue < 0.05:
        print(
            "Interpretation: significant difference "
            "in paired correctness at alpha=0.05."
        )
    else:
        print(
            "Interpretation: no statistically significant "
            "difference in paired correctness at alpha=0.05."
        )

    # --------------------------------------------------------
    # Save a compact summary
    # --------------------------------------------------------

    with open(
        OUTPUT_SUMMARY,
        "w",
        encoding="utf-8",
    ) as f:

        f.write(
            "BRAIN TUMOR ENSEMBLE ANALYSIS
"
        )

        f.write(
            "========================================

"
        )

        f.write(
            f"ResNet50 accuracy: "
            f"{resnet_metrics['accuracy'] * 100:.4f}%\n"
        )

        f.write(
            f"EfficientNetB2-CBAM accuracy: "
            f"{effnet_metrics['accuracy'] * 100:.4f}%\n"
        )

        f.write(
            f"Best ResNet weight: "
            f"{final_resnet_weight:.4f}\n"
        )

        f.write(
            f"Best EfficientNet weight: "
            f"{final_effnet_weight:.4f}\n"
        )

        f.write(
            f"Ensemble accuracy: "
            f"{final_metrics['accuracy'] * 100:.4f}%\n"
        )

        f.write(
            f"Ensemble macro F1: "
            f"{final_metrics['macro_f1'] * 100:.4f}%\n"
        )

        f.write(
            f"Backbone disagreements: "
            f"{disagreement_count}\n"
        )

        f.write(
            f"Errors corrected by ensemble: "
            f"{correction_count}\n"
        )

        f.write(
            f"Correct predictions lost: "
            f"{hurt_count}\n"
        )

        f.write(
            f"McNemar statistic: "
            f"{result.statistic}\n"
        )

        f.write(
            f"McNemar p-value: "
            f"{result.pvalue:.6g}\n"
        )

    print(
        f"\n[SAVED] {OUTPUT_CSV}"
    )

    print(
        f"[SAVED] {OUTPUT_SUMMARY}"
    )


if __name__ == "__main__":
    main()
