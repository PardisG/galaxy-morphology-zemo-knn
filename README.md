# Galaxy Morphology Classification (ZEMO + KNN)

A standalone, leak-free Python pipeline for classifying galaxy morphologies (e.g., **Spiral**, **Elliptical**, and **Odd objects** from SDSS / Galaxy Zoo 2) using rotation-invariant **Zernike moments** via [`ZEMO`](https://pypi.org/project/ZEMO/) and **K-Nearest Neighbors (KNN)**.

This repository provides a clean, interpretable classical machine-learning baseline complementary to SVM and deep-learning (1D/2D CNN) studies of Zernike-moment galaxy representations.

**Author:** Pardis Garavand (M.Sc. Candidate in Astronomy & Astrophysics, Kharazmi University)

## Pipeline Highlights
- **Feature Extraction (`ZEMO`):** Computes rotation-invariant Zernike moment magnitudes $\vert{}Z_p^q\vert{}$ (default: $200 \times 200$ grayscale cutouts, $p_{\max} = 45 \rightarrow 1081$ features) or loads precomputed class-level ZM CSV tables.
- **Leak-Free Modeling:** Wraps `StandardScaler` and `KNeighborsClassifier` inside a `scikit-learn` `Pipeline`, with optional $Z_0^0$ total-intensity normalization and 5-fold stratified cross-validation hyperparameter tuning.
- **Imbalance-Aware Evaluation:** Evaluates across repeated stratified 75% / 25% splits and reports Accuracy, weighted Precision/Recall/F1, ROC-AUC, and support-weighted **True Skill Statistic (TSS)**, alongside saved confusion matrix and ROC curve plots.

## Installation

```bash
git clone [https://github.com/PardisG/galaxy-morphology-zemo-knn.git](https://github.com/PardisG/galaxy-morphology-zemo-knn.git)
cd galaxy-morphology-zemo-knn
pip install -r requirements.txt
```

## Usage

### Option A: From class-organized galaxy images
Organize your images as `data/images/<class_name>/*.jpg` (e.g., `spiral/`, `elliptical/`, `odd/`), then run:

```bash
python zemo_knn_classifier.py \
  --image-dir data/images \
  --image-size 200 \
  --order 45 \
  --save-zms data/zms_csv \
  --normalize-z00 \
  --tune \
  --n-runs 10 \
  --output-dir outputs
```

### Option B: From precomputed Zernike moment CSVs
Place one CSV per class inside `data/zms_csv/` (e.g., `spiral_zms.csv`, `elliptical_zms.csv`, `odd_zms.csv`), then run:

```bash
python zemo_knn_classifier.py \
  --zm-csv-dir data/zms_csv \
  --normalize-z00 \
  --tune \
  --n-runs 10 \
  --output-dir outputs
```

## Outputs
Running the script generates the following artifacts inside `--output-dir`:
- `metrics_summary.csv` — Mean and standard deviation of Accuracy, Precision, Recall, F1, TSS, and ROC-AUC.
- `classification_report.txt` — Per-class precision, recall, and F1-score breakdown.
- `confusion_matrix.png` — Confusion matrix visualization.
- `roc_curve.png` — Binary or one-vs-rest multiclass ROC curves.

## References
- H. Safari, N. Alipour, H. Ghaderi, & **P. Garavand** (2023), *"Zernike moments description of solar and astronomical features: Python code"*, IJAA, 10, 267 ([arXiv:2308.13562](https://arxiv.org/abs/2308.13562)).
- H. Ghaderi, N. Alipour, & H. Safari (2025), *"Galaxy Morphological Classification with Zernike Moments and Machine Learning Approaches"*, ApJS, 277:10 ([doi:10.3847/1538-4365/ada8ab](https://doi.org/10.3847/1538-4365/ada8ab)).

## License
Distributed under the MIT License. See `LICENSE` for details.
