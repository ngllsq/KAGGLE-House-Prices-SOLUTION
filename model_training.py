import joblib
from pathlib import Path

def train_final_model(X_train, y_train, preprocessor_factory, model_factory):
    preprocessor = preprocessor_factory()
    X_train_preprocessed = preprocessor.fit_transform(X_train)

    model = model_factory()
    model.fit(X_train_preprocessed, y_train)

    # Save preprocessor and model
    save_objects(preprocessor, model)

    return preprocessor, model
 
def save_objects(preprocessor, model):
    models_dir = Path('models')
    models_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(preprocessor, models_dir / 'preprocessor.pkl')
    joblib.dump(model, models_dir / 'model.pkl')

    return None