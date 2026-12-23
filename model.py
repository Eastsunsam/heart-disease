from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


model_and_param = {
    'decision_tree': {
        'model': DecisionTreeClassifier(),
          'param': {}
        },
    'random_forest': {
        'model': RandomForestClassifier(),
        'param': {
            'n_estimators': [50, 100, 200],
            'max_depth': [10, 20, 30],
            'min_samples_split': [5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
    }


}


