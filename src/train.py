import joblib
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.ensemble import GradientBoostingClassifier

from src.preprocess import load_data, prepare_data


DATA_PATH = "data/ai4i20202_aumented.csv"
MODEL_PATH = "models/maintenance_model.pkl"


def train():
    df = load_data(DATA_PATH)
    X, y = prepare_data(df)

    categorical_cols = X.select_dtypes(include=["str", "object"]).columns.tolist()
    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", MinMaxScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )

    
    gb_params = {
        'learning_rate': 0.1671636358418391, 
        'max_depth': 2, 
        'max_features': 'sqrt', 
        'min_samples_leaf': 19, 
        'min_samples_split': 22, 
        'n_estimators': 243, 
        'subsample': 0.8767580790770773,
        'random_state': 42  
    }

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", GradientBoostingClassifier(**gb_params))
        ]
    )

    model.fit(X, y)

    Path("models").mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print(f"Modelo GradientBoosting guardado exitosamente en: {MODEL_PATH}")


if __name__ == "__main__":
    train()