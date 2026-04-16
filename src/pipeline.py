from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data_generator import generate_employee_dataset, save_dataset
from src.evaluate import save_confusion_matrix, save_feature_plot, save_metrics
from src.model import get_model
from src.preprocess import build_preprocessor, split_features_target, NUMERIC_FEATURES, CATEGORICAL_FEATURES


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "employee_performance_data.csv"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"


def run_training_pipeline() -> None:
    print("[1/6] Generating synthetic employee dataset...")
    df = generate_employee_dataset(n_samples=1200, random_state=42)
    save_dataset(df, DATA_PATH)

    print("[2/6] Splitting features and target...")
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("[3/6] Building preprocessing pipeline and model...")
    preprocessor = build_preprocessor()
    model = get_model()

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])

    print("[4/6] Training model...")
    pipeline.fit(X_train, y_train)

    print("[5/6] Evaluating model...")
    y_pred = pipeline.predict(X_test)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    metrics = save_metrics(y_test, y_pred, OUTPUT_DIR / "metrics.csv")
    save_confusion_matrix(y_test, y_pred, OUTPUT_DIR / "confusion_matrix.png")
    save_feature_plot(df, OUTPUT_DIR / "avg_performance_by_department.png")

    print("[6/6] Saving artifacts...")
    trained_preprocessor = pipeline.named_steps["preprocessor"]
    trained_model = pipeline.named_steps["model"]

    joblib.dump(trained_model, MODEL_DIR / "performance_model.joblib")
    joblib.dump(trained_preprocessor, MODEL_DIR / "preprocessor.joblib")
    joblib.dump(NUMERIC_FEATURES + CATEGORICAL_FEATURES, MODEL_DIR / "model_features.joblib")

    sample_predictions = X_test.head(10).copy()
    sample_predictions["predicted_label"] = y_pred[:10]
    sample_predictions.to_csv(OUTPUT_DIR / "sample_predictions.csv", index=False)

    summary = pd.DataFrame([
        {
            "dataset_rows": len(df),
            "dataset_columns": len(df.columns),
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "accuracy": round(metrics["accuracy"], 4),
        }
    ])
    summary.to_csv(OUTPUT_DIR / "run_summary.csv", index=False)

    print("Training complete.")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Dataset saved at: {DATA_PATH}")
    print(f"Outputs saved in: {OUTPUT_DIR}")
    print(f"Model saved in: {MODEL_DIR}")
