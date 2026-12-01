import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_dataset, validate_dataset
from src.modeling import evaluate_models, FEATURES


def test_dataset_and_model_pipeline_smoke():
    df, source, official = load_dataset(prefer_official=False)
    validate_dataset(df)
    result = evaluate_models(df.sample(n=min(2500, len(df)), random_state=42))
    assert len(result["results"]) == 7
    assert set(["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC"]).issubset(result["results"].columns)
    assert result["best_name"] in result["fitted"]
