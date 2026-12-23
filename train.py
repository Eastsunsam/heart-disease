import json
from pathlib import Path

import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from data import scaler, x_test_scaled, x_train, x_train_scaled, y_test, y_train
from model import model_and_param

artifact_dir = Path(__file__).resolve().parent / 'artifact'
artifact_dir.mkdir(exist_ok=True)

best_result = None

for name, config in model_and_param.items():
    grid_search = GridSearchCV(
        estimator=config['model'],
        param_grid=config.get('param', {}),
        cv=5,
        scoring='accuracy',
        n_jobs=-1,
    )
    grid_search.fit(x_train_scaled, y_train)

    best_model = grid_search.best_estimator_
    best_score = grid_search.best_score_
    y_pred = best_model.predict(x_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    classification_rep = classification_report(y_test, y_pred)
    confusion_mat = confusion_matrix(y_test, y_pred)

    result = {
        'name': name,
        'best_score': best_score,
        'best_params': grid_search.best_params_,
        'accuracy': accuracy,
        'model': best_model,
        'classification_report': classification_rep,
        'confusion_matrix': confusion_mat,
    }

    if best_result is None or result['best_score'] > best_result['best_score']:
        best_result = result

    print(f'Model: {name}')
    print(f'Best CV Score: {best_score:.3f}')
    print(f'Best Parameters: {grid_search.best_params_}')
    print(f'Accuracy: {accuracy:.3f}')
    print('Classification Report:')
    print(classification_rep)
    print('Confusion Matrix:')
    print(confusion_mat)
    print()

if best_result is None:
    raise ValueError('No valid model was trained.')

best_pipeline = Pipeline(
    [
        ('scaler', scaler),
        ('classifier', best_result['model']),
    ]
)
joblib.dump(best_pipeline, artifact_dir / 'best_model.joblib')
with open(artifact_dir / 'best_model_metrics.json', 'w', encoding='utf-8') as file:
    json.dump(
        {
            'model_name': best_result['name'],
            'best_cv_score': best_result['best_score'],
            'best_params': best_result['best_params'],
            'test_accuracy': best_result['accuracy'],
            'feature_names': x_train.columns.tolist(),
        },
        file,
        indent=2,
    )

print(f'Best model saved to: {artifact_dir / "best_model.joblib"}')
print(f'Best model name: {best_result["name"]}')
print(f'Best CV score: {best_result["best_score"]:.3f}')
print(f'Test accuracy: {best_result["accuracy"]:.3f}')