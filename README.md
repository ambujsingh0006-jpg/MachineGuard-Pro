# MachineGuard Pro — AI Predictive Maintenance

An end-to-end Streamlit + scikit-learn portfolio application for machine-failure classification. Includes 7 classifiers, model comparison, hold-out metrics, confusion matrix, classification report, optional cross-validation, single-record prediction, CSV batch prediction, and permutation feature importance.

## Dataset transparency

The app first attempts to download the official [UCI AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+). UCI describes it as a **synthetic benchmark dataset** with 10,000 instances, not real factory telemetry. It is CC BY 4.0; cite UCI and the dataset DOI (10.24432/C5HS5C). If download is unavailable, the app transparently falls back to `data/demo_synthetic.csv`, a generated demo dataset. Metrics from the fallback must not be presented as UCI benchmark results.

## Run on macOS

1. Extract the ZIP.
2. Open Terminal and `cd` into `MachineGuard_Pro`.
3. Run `chmod +x run_local_mac.command && ./run_local_mac.command`, or manually:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The first launch attempts the UCI download; if unavailable, the app uses the included demo fallback. The app trains seven classifiers on first use, which may take a little time.

## Deploy on Streamlit Community Cloud

1. Upload the contents of this folder to a public GitHub repository (ensure `app.py` is at repository root).
2. Open https://share.streamlit.io/ and create an app.
3. Select the repository, branch `main`, and main file path `app.py`.
4. Deploy. The cloud environment needs internet access to download official UCI data; if unavailable, it uses the bundled demo data.

## Models

Logistic Regression, Decision Tree, Random Forest, Extra Trees, SVM (RBF), K-Nearest Neighbors, Gradient Boosting.

## Evaluation

Accuracy, Precision, Recall, F1-score, ROC-AUC, PR-AUC, Specificity and Balanced Accuracy. Model selection uses hold-out F1-score with Recall as tie-breaker. An optional stratified 3-fold CV is available for the selected model.

## Leakage control

Input features are limited to Type, Air temperature, Process temperature, Rotational speed, Torque and Tool wear. Identifier columns and failure-mode labels (TWF/HDF/PWF/OSF/RNF) are excluded from model input because they leak information about the target.

## Important limitations

This is an educational/portfolio decision-support prototype, not a certified industrial control or safety system. High test metrics do not guarantee performance on real machines. Real deployment requires actual sensor data, temporal and external validation, calibration, threshold/cost analysis, monitoring and domain/safety review.
