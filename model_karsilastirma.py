"""
9. Konu: Model Karşılaştırma ve Model Kartı

Aynı veri üzerinde 3 modeli 5-katlı çapraz doğrulama ile karşılaştırır,
en iyi modeli joblib ile kaydeder ve sonuçları outputs/ klasörüne yazar.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
N_FOLDS = 5
OUTPUT_DIR = Path(__file__).parent / "outputs"


def build_models():
    """Karşılaştırılacak modelleri, her biri ölçekleme adımıyla birlikte döndürür."""
    estimators = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(
            n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }
    return {
        name: Pipeline([("scaler", StandardScaler()), ("model", est)])
        for name, est in estimators.items()
    }


def compare_models(X, y):
    """Her modeli 5-katlı çapraz doğrulama ile değerlendirir ve bir tablo döndürür."""
    cv = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "MAE": "neg_mean_absolute_error",
        "RMSE": "neg_root_mean_squared_error",
        "R2": "r2",
    }

    rows = []
    for name, pipeline in build_models().items():
        scores = cross_validate(pipeline, X, y, cv=cv, scoring=scoring)
        row = {"Model": name}
        for metric in ["MAE", "RMSE", "R2"]:
            values = scores[f"test_{metric}"]
            if metric in ("MAE", "RMSE"):
                values = -values  # sklearn hata metriklerini negatif döndürür
            row[f"{metric}_ortalama"] = values.mean()
            row[f"{metric}_std"] = values.std()
        rows.append(row)

    return pd.DataFrame(rows).sort_values("R2_ortalama", ascending=False)


def save_best_model(X, y, results):
    """En yüksek R² skorlu modeli tüm veriyle yeniden eğitip kaydeder."""
    best_name = results.iloc[0]["Model"]
    best_pipeline = build_models()[best_name]
    best_pipeline.fit(X, y)

    model_path = OUTPUT_DIR / "en_iyi_model.joblib"
    joblib.dump(best_pipeline, model_path)
    return best_name, model_path


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    data = fetch_california_housing(as_frame=True)
    X, y = data.data, data.target  # y: medyan ev değeri (100.000 USD birimi)

    results = compare_models(X, y)
    results.to_csv(OUTPUT_DIR / "karsilastirma_tablosu.csv", index=False)

    best_name, model_path = save_best_model(X, y, results)

    print(results.to_string(index=False))
    print(f"\nEn iyi model: {best_name}")
    print(f"Kaydedildi: {model_path}")


if __name__ == "__main__":
    main()
