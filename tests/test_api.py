import logging

import numpy as np
import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

import api


API_KEY = 'test-api-key-that-is-at-least-32-chars'
VALID_FEATURES = {
    'age': 63,
    'sex': 1,
    'cp': 3,
    'trestbps': 145,
    'chol': 233,
    'fbs': 1,
    'restecg': 0,
    'thalach': 150,
    'exang': 0,
    'oldpeak': 2.3,
    'slope': 0,
    'ca': 0,
    'thal': 1,
}


class StubModel:
    classes_ = np.array([0, 1])

    def predict(self, features):
        assert features.columns.tolist() == api.HEART_FEATURES
        assert features.iloc[0].to_dict() == VALID_FEATURES
        return np.array([1])

    def predict_proba(self, features):
        return np.array([[0.2, 0.8]])


class FailingModel:
    def predict(self, features):
        raise RuntimeError('model inference failed')


class InputFailingModel:
    def __init__(self, error):
        self.error = error

    def predict(self, features):
        raise self.error('model rejected features')


class PredictionOnlyModel:
    def predict(self, features):
        return np.array([0])


class UnexpectedClassModel:
    def predict(self, features):
        return np.array([2])


class InvalidProbabilityModel:
    classes_ = np.array([0, 1])

    def __init__(self, probabilities):
        self.probabilities = probabilities

    def predict(self, features):
        return np.array([1])

    def predict_proba(self, features):
        return np.array([self.probabilities])


class LogCollector(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api.app.state, 'model', StubModel(), raising=False)
    monkeypatch.setattr(
        api.app.state,
        'metadata',
        {
            'model_name': 'test-model',
            'best_cv_score': 0.91,
            'test_accuracy': 0.88,
            'best_params': {'max_depth': 5},
        },
        raising=False,
    )
    monkeypatch.setattr(api.app.state, 'api_key', API_KEY, raising=False)
    return TestClient(api.app)


def fail_model_inference(client):
    api.app.state.model = FailingModel()
    return client.post(
        '/predict',
        json=VALID_FEATURES,
        headers={'X-API-Key': API_KEY},
    )


def metric_value(metrics_text, name, **labels):
    for family in text_string_to_metric_families(metrics_text):
        for sample in family.samples:
            if sample.name == name and all(
                sample.labels.get(key) == value for key, value in labels.items()
            ):
                return sample.value
    return 0


def test_health_is_public_and_has_security_headers(client):
    response = client.get('/health')

    assert response.status_code == 200
    assert response.json() == {'status': 'ok'}
    assert response.headers['cache-control'] == 'no-store'
    assert response.headers['x-content-type-options'] == 'nosniff'


def test_ready_returns_ok_when_model_is_loaded(client):
    response = client.get('/ready')

    assert response.status_code == 200
    assert response.json() == {'status': 'ready'}


def test_model_info_requires_api_key_and_returns_metadata(client):
    unauthorized = client.get('/model-info')
    unauthorized_prediction = client.post('/predict', json=VALID_FEATURES)
    authorized = client.get('/model-info', headers={'X-API-Key': API_KEY})

    assert unauthorized.status_code == 401
    assert unauthorized_prediction.status_code == 401
    assert authorized.status_code == 200
    assert authorized.json() == {
        'model_name': 'test-model',
        'best_cv_score': 0.91,
        'test_accuracy': 0.88,
        'best_params': {'max_depth': 5},
    }


@pytest.mark.parametrize(
    ('path', 'method', 'body'),
    [
        ('/model-info', 'get', None),
        ('/predict', 'post', VALID_FEATURES),
    ],
)
def test_api_rejects_incorrect_api_key(client, path, method, body):
    headers = {'X-API-Key': 'incorrect-api-key'}
    if method == 'get':
        response = client.get(path, headers=headers)
    else:
        response = client.post(path, json=body, headers=headers)

    assert response.status_code == 401
    assert response.json() == {'detail': 'Invalid or missing API key'}


def test_predict_returns_prediction_and_probability(client):
    response = client.post(
        '/predict',
        json=VALID_FEATURES,
        headers={'X-API-Key': API_KEY},
    )

    assert response.status_code == 200
    assert response.json() == {
        'prediction': 1,
        'prediction_label': 'heart disease',
        'heart_disease_probability': 0.8,
    }


def test_predict_succeeds_when_model_has_no_predict_proba(client):
    api.app.state.model = PredictionOnlyModel()

    response = client.post(
        '/predict',
        json=VALID_FEATURES,
        headers={'X-API-Key': API_KEY},
    )

    assert response.status_code == 200
    assert response.json() == {
        'prediction': 0,
        'prediction_label': 'no heart disease',
    }


def test_predict_rejects_unexpected_model_class(client):
    api.app.state.model = UnexpectedClassModel()

    response = client.post(
        '/predict',
        json=VALID_FEATURES,
        headers={'X-API-Key': API_KEY},
    )

    assert response.status_code == 500
    assert response.json() == {'detail': 'Prediction failed'}


@pytest.mark.parametrize(
    'probabilities',
    [
        [0.2, 1.1],
        [0.2, np.nan],
        [0.2, 0.2],
    ],
)
def test_predict_rejects_invalid_probability_output(client, probabilities):
    api.app.state.model = InvalidProbabilityModel(probabilities)

    response = client.post(
        '/predict',
        json=VALID_FEATURES,
        headers={'X-API-Key': API_KEY},
    )

    assert response.status_code == 500
    assert response.json() == {'detail': 'Prediction failed'}


def test_predict_rejects_oversized_request(client):
    request_body = ' ' * (api.MAX_REQUEST_BYTES + 1)

    response = client.post(
        '/predict',
        content=request_body,
        headers={'Content-Type': 'application/json'},
    )

    assert response.status_code == 413
    assert response.json() == {
        'detail': 'Request body exceeds the 16 KiB limit',
    }


def test_predict_returns_server_error_when_model_inference_fails(client):
    response = fail_model_inference(client)

    assert response.status_code == 500
    assert response.json() == {'detail': 'Prediction failed'}


@pytest.mark.parametrize('error', [ValueError, TypeError])
def test_predict_maps_model_value_and_type_errors_to_422(client, error):
    api.app.state.model = InputFailingModel(error)

    response = client.post(
        '/predict',
        json=VALID_FEATURES,
        headers={'X-API-Key': API_KEY},
    )

    assert response.status_code == 422
    assert response.json() == {
        'detail': 'Feature values are not accepted by the model',
    }


def test_model_inference_failure_is_logged(client):
    handler = LogCollector()
    api.logger.addHandler(handler)
    try:
        fail_model_inference(client)
    finally:
        api.logger.removeHandler(handler)
    error_records = [
        record
        for record in handler.records
        if getattr(record, 'event', None) == 'prediction_failed'
    ]
    assert len(error_records) == 1
    assert error_records[0].error_type == 'RuntimeError'
    assert error_records[0].exc_info is not None


def test_model_inference_failure_increments_prometheus_error_counters(client):
    before_metrics = client.get('/metrics').text
    before_prediction_errors = metric_value(
        before_metrics,
        'heart_disease_predictions_total',
        status='error',
    )
    before_http_errors = metric_value(
        before_metrics,
        'heart_disease_http_requests_total',
        method='POST',
        path='/predict',
        status_code='500',
    )

    response = fail_model_inference(client)
    after_metrics = client.get('/metrics').text

    assert response.status_code == 500
    assert metric_value(
        after_metrics,
        'heart_disease_predictions_total',
        status='error',
    ) == before_prediction_errors + 1
    assert metric_value(
        after_metrics,
        'heart_disease_http_requests_total',
        method='POST',
        path='/predict',
        status_code='500',
    ) == before_http_errors + 1


@pytest.mark.parametrize(
    ('updates', 'extra_field'),
    [
        ({'age': 17}, None),
        ({'sex': '1'}, None),
        ({}, 'unexpected'),
    ],
)
def test_predict_rejects_invalid_features(client, updates, extra_field):
    features = {**VALID_FEATURES, **updates}
    if extra_field is not None:
        features[extra_field] = 1

    response = client.post(
        '/predict',
        json=features,
        headers={'X-API-Key': API_KEY},
    )

    assert response.status_code == 422
    assert response.json()['detail']
