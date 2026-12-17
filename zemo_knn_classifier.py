#!/usr/bin/env python3
"""
Galaxy Morphological Classification using Zernike Moments (ZEMO) and KNN.
Author: Pardis Garavand (M.Sc. Candidate in Astrophysics, Kharazmi University)

Pipeline overview:
1. Extract rotation-invariant Zernike moment magnitudes |Z_p^q| from galaxy
   images via the ZEMO package (or load precomputed ZM feature CSVs).
2. Normalize moments by Z_0^0 (optional) and apply leak-free feature scaling
   inside a scikit-learn Pipeline.
3. Tune K-Nearest Neighbors (KNN) hyperparameters via stratified cross-validation
   or evaluate over repeated stratified train/test splits (75% / 25%).
4. Report Accuracy, weighted Precision/Recall/F1, ROC-AUC, and True Skill
   Statistic (TSS), and save confusion matrix and ROC curve plots.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

VALID_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


# ==============================================================================
# 1. FEATURE EXTRACTION & DATA LOADING
# ==============================================================================

def extract_zernike_moments_from_images(
    image_root: Path,
    image_size: int = 200,
    zernike_order: int = 45,
    save_csv_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Compute Zernike moment magnitudes |Z_p^q| for class-organized image folders.

    Expected directory structure:
        image_root/
            spiral/      (*.jpg / *.png)
            elliptical/  (*.jpg / *.png)
            odd/         (*.jpg / *.png)
    """
    from ZEMO import zemo

    class_dirs = sorted([d for d in image_root.iterdir() if d.is_dir()])
    if len(class_dirs) < 2:
        raise ValueError(
            f"Expected at least 2 class subdirectories inside {image_root}."
        )

    logger.info(
        "Precomputing Zernike basis functions (size=%dx%d, p_max=%d)...",
        image_size,
        image_size,
        zernike_order,
    )
    zbfstr = zemo.zernike_bf(image_size, zernike_order, 1)

    features_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    class_names: list[str] = []

    if save_csv_dir is not None:
        save_csv_dir.mkdir(parents=True, exist_ok=True)

    for class_idx, class_dir in enumerate(class_dirs):
        img_paths = sorted(
            [p for p in class_dir.iterdir() if p.suffix.lower() in VALID_IMAGE_EXTS]
        )
        if not img_paths:
            logger.warning("Skipping empty class folder: %s", class_dir.name)
            continue

        class_moments = []
        for img_path in tqdm(img_paths, desc=f"ZMs [{class_dir.name}]"):
            with Image.open(img_path) as img:
                # Standard luminance grayscale: I = 0.299 R + 0.587 G + 0.114 B
                gray = img.convert("L").resize(
                    (image_size, image_size), Image.Resampling.BILINEAR
                )
                arr = np.asarray(gray, dtype=np.float64)
            zm = np.abs(zemo.zernike_mom(arr, zbfstr))
            class_moments.append(zm)

        class_arr = np.asarray(class_moments, dtype=np.float64)
        features_list.append(class_arr)
        labels_list.append(np.full(len(class_arr), class_idx, dtype=np.int64))
        class_names.append(class_dir.name)

        if save_csv_dir is not None:
            out_csv = save_csv_dir / f"{class_dir.name}_zms.csv"
            pd.DataFrame(class_arr).to_csv(out_csv, index=False)
            logger.info("Saved extracted ZMs to %s", out_csv)

    X = np.vstack(features_list)
    y = np.concatenate(labels_list)
    return X, y, class_names


def load_precomputed_zm_csvs(
    csv_dir: Path,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Load precomputed Zernike moment CSV files (one CSV per morphological class).
    """
    csv_files = sorted(csv_dir.glob("*.csv"))
    if len(csv_files) < 2:
        raise ValueError(f"Expected at least 2 class CSV files inside {csv_dir}.")

    features_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    class_names: list[str] = []

    for class_idx, csv_path in enumerate(csv_files):
        df = pd.read_csv(csv_path)
        df = df.loc[:, ~df.columns.str.contains(r"^Unnamed")]
        arr = df.to_numpy(dtype=np.float64)

        class_label = csv_path.stem.replace("_zms", "").replace("_zm", "")
        features_list.append(arr)
        labels_list.append(np.full(len(arr), class_idx, dtype=np.int64))
        class_names.append(class_label)
        logger.info("Loaded %s: %d samples x %d features", class_label, *arr.shape)

    X = np.vstack(features_list)
    y = np.concatenate(labels_list)
    return X, y, class_names


def normalize_by_z00(X: np.ndarray) -> np.ndarray:
    """Normalize each sample's Zernike moments by its Z_0^0 total-intensity moment."""
    z00 = X[:, 0:1]
    safe_z00 = np.where(z00 > 0.0, z00, 1.0)
    return X / safe_z00


# ==============================================================================
# 2. METRICS & VISUALIZATION
# ==============================================================================

def compute_weighted_tss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute support-weighted True Skill Statistic (TSS = TPR - FPR).
    Works identically for binary and one-vs-rest multiclass confusion matrices.
    """
    cm = confusion_matrix(y_true, y_pred)
    total = cm.sum()
    if total == 0:
        return 0.0

    tss_weighted = 0.0
    for c in range(cm.shape[0]):
        tp = cm[c, c]
        fn = cm[c, :].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = total - (tp + fn + fp)
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        support = tp + fn
        tss_weighted += (support / total) * (tpr - fpr)
    return float(tss_weighted)


def save_confusion_matrix_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    out_path: Path,
) -> None:
    """Save a publication-ready confusion matrix figure."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title("ZEMO + KNN Confusion Matrix")
    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_roc_curve_plot(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    class_names: list[str],
    out_path: Path,
) -> None:
    """Save binary or one-vs-rest multiclass ROC curves."""
    n_classes = len(class_names)
    fig, ax = plt.subplots(figsize=(7.0, 5.5))

    if n_classes == 2:
        fpr, tpr, _ = roc_curve(y_true, y_proba[:, 1])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2, label=f"{class_names[1]} (AUC = {roc_auc:.3f})")
    else:
        y_bin = label_binarize(y_true, classes=list(range(n_classes)))
        for idx, name in enumerate(class_names):
            fpr, tpr, _ = roc_curve(y_bin[:, idx], y_proba[:, idx])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="black", lw=1.2, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ZEMO + KNN ROC Curve")
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


# ==============================================================================
# 3. TRAINING & EVALUATION PIPELINE
# ==============================================================================

def build_knn_pipeline(n_neighbors: int, weights: str, metric: str) -> Pipeline:
    """Create a leak-free StandardScaler + KNN classification pipeline."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "knn",
                KNeighborsClassifier(
                    n_neighbors=n_neighbors,
                    weights=weights,
                    metric=metric,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def run_experiment(
    X: np.ndarray,
    y: np.ndarray,
    class_names: list[str],
    test_size: float,
    n_runs: int,
    tune_hyperparams: bool,
    k_neighbors: int,
    weights: str,
    metric: str,
    output_dir: Path,
    seed: int = 42,
) -> None:
    """Train and evaluate the ZEMO + KNN classifier across stratified splits."""
    output_dir.mkdir(parents=True, exist_ok=True)
    n_classes = len(class_names)

    best_params = {
        "n_neighbors": k_neighbors,
        "weights": weights,
        "metric": metric,
    }

    if tune_hyperparams:
        logger.info("Tuning KNN hyperparameters with 5-fold stratified CV...")
        X_tr, _, y_tr, _ = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=seed
        )
        grid = GridSearchCV(
            estimator=build_knn_pipeline(k_neighbors, weights, metric),
            param_grid={
                "knn__n_neighbors": [3, 5, 7, 11, 15, 21],
                "knn__weights": ["uniform", "distance"],
                "knn__metric": ["euclidean", "manhattan"],
            },
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed),
            scoring="f1_weighted",
            n_jobs=-1,
        )
        grid.fit(X_tr, y_tr)
        best_params = {
            "n_neighbors": grid.best_params_["knn__n_neighbors"],
            "weights": grid.best_params_["knn__weights"],
            "metric": grid.best_params_["knn__metric"],
        }
        logger.info("Best CV parameters: %s (F1=%.4f)", best_params, grid.best_score_)

    metrics_history: list[dict[str, float]] = []
    last_eval = None

    for run_idx in range(n_runs):
        run_seed = seed + run_idx
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=run_seed
        )
        pipe = build_knn_pipeline(**best_params)
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)

        if n_classes == 2:
            roc_auc = float(roc_auc_score(y_test, y_proba[:, 1]))
        else:
            roc_auc = float(
                roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted")
            )

        metrics_history.append(
            {
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "precision_weighted": float(
                    precision_score(y_test, y_pred, average="weighted", zero_division=0)
                ),
                "recall_weighted": float(
                    recall_score(y_test, y_pred, average="weighted", zero_division=0)
                ),
                "f1_weighted": float(
                    f1_score(y_test, y_pred, average="weighted", zero_division=0)
                ),
                "tss_weighted": compute_weighted_tss(y_test, y_pred),
                "roc_auc_weighted": roc_auc,
            }
        )
        last_eval = (y_test, y_pred, y_proba)

    metrics_df = pd.DataFrame(metrics_history)
    summary_df = pd.DataFrame(
        {"mean": metrics_df.mean(), "std": metrics_df.std(ddof=1 if n_runs > 1 else 0)}
    )
    summary_df.to_csv(output_dir / "metrics_summary.csv")

    logger.info("Evaluation Summary (%d stratified split(s)):\n%s", n_runs, summary_df.round(4))

    if last_eval is not None:
        y_test, y_pred, y_proba = last_eval
        report = classification_report(
            y_test, y_pred, target_names=class_names, digits=4, zero_division=0
        )
        (output_dir / "classification_report.txt").write_text(report, encoding="utf-8")
        save_confusion_matrix_plot(
            y_test, y_pred, class_names, output_dir / "confusion_matrix.png"
        )
        save_roc_curve_plot(
            y_test, y_proba, class_names, output_dir / "roc_curve.png"
        )
        logger.info("Saved figures and reports to %s", output_dir)


# ==============================================================================
# 4. COMMAND-LINE INTERFACE
# ==============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Galaxy morphological classification with ZEMO Zernike moments and KNN."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--image-dir",
        type=Path,
        help="Root directory with one subfolder per galaxy morphology class.",
    )
    source.add_argument(
        "--zm-csv-dir",
        type=Path,
        help="Directory containing precomputed Zernike moment CSVs (one per class).",
    )
    parser.add_argument("--image-size", type=int, default=200, help="Square resize dimension (default: 200).")
    parser.add_argument("--order", type=int, default=45, help="Maximum Zernike order p_max (default: 45).")
    parser.add_argument("--save-zms", type=Path, default=None, help="Optional folder to cache extracted ZMs as CSVs.")
    parser.add_argument("--normalize-z00", action="store_true", help="Normalize moments by Z_0^0 total brightness.")
    parser.add_argument("--test-size", type=float, default=0.25, help="Test split fraction (default: 0.25).")
    parser.add_argument("--n-runs", type=int, default=10, help="Number of repeated stratified splits (default: 10).")
    parser.add_argument("--tune", action="store_true", help="Run 5-fold CV hyperparameter search for KNN.")
    parser.add_argument("--k", type=int, default=7, help="Number of neighbors if --tune is not set (default: 7).")
    parser.add_argument("--weights", choices=["uniform", "distance"], default="distance")
    parser.add_argument("--metric", choices=["euclidean", "manhattan", "cosine"], default="euclidean")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Directory for reports and figures.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed (default: 42).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.image_dir is not None:
        X, y, class_names = extract_zernike_moments_from_images(
            image_root=args.image_dir,
            image_size=args.image_size,
            zernike_order=args.order,
            save_csv_dir=args.save_zms,
        )
    else:
        X, y, class_names = load_precomputed_zm_csvs(args.zm_csv_dir)

    if args.normalize_z00:
        X = normalize_by_z00(X)

    logger.info(
        "Dataset ready: %d samples, %d Zernike features, classes=%s",
        X.shape[0],
        X.shape[1],
        class_names,
    )
    run_experiment(
        X=X,
        y=y,
        class_names=class_names,
        test_size=args.test_size,
        n_runs=args.n_runs,
        tune_hyperparams=args.tune,
        k_neighbors=args.k,
        weights=args.weights,
        metric=args.metric,
        output_dir=args.output_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
