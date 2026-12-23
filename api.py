from contextlib import asynccontextmanager
import hmac
import json
import logging
import math
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import AsyncIterator

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.exceptions import RequestValidationError
from fastapi.security import APIKeyHeader
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat
from sklearn import __version__ as sklearn_version
from starlette.middleware.base import RequestResponseEndpoint
from starlette.responses import JSONResponse, Response

ARTIFACT_DIR = Path(__file__).resolve().parent / 'artifact'
MODEL_PATH = ARTIFACT_DIR / 'best_model.joblib'
METRICS_PATH = ARTIFACT_DIR / 'best_model_metrics.json'
MAX_REQUEST_BYTES = 16 * 1024
MIN_API_KEY_LENGTH = 32
API_KEY_HEADER = APIKeyHeader(name='X-API-Key', auto_error=False)

HTTP_REQUESTS = Counter(
    'heart_disease_http_requests_total',
    'HTTP requests handled by the inference API.',
    ['method', 'path', 'status_code'],
)
HTTP_REQUEST_DURATION = Histogram(
    'heart_disease_http_request_duration_seconds',
    'HTTP request duration in seconds.',
    ['method', 'path'],
)
PREDICTIONS = Counter(
    'heart_disease_predictions_total',
    'Prediction requests completed by the inference API.',
    ['status'],
)
MODEL_LOADED = Gauge(
    'heart_disease_model_loaded',
    'Whether the trained model artifact loaded successfully.',
)


class JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        log_entry: dict[str, object] = {
            'timestamp': self.formatTime(record, datefmt='%Y-%m-%dT%H:%M:%S%z'),
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
        }
        for field in (
            'event',
            'method',
            'path',
            'status_code',
            'duration_seconds',
            'model_name',
            'sklearn_version',
            'error_type',
        ):
            if hasattr(record, field):
                log_entry[field] = getattr(record, field)
        if record.exc_info:
            log_entry['exception'] = self.formatException(record.exc_info)
        return json.dumps(log_entry)


logger = logging.getLogger('heart_disease_api')
logger.setLevel(logging.INFO)
log_handler = logging.StreamHandler(sys.stdout)
log_handler.setFormatter(JsonLogFormatter())
logger.addHandler(log_handler)
logger.propagate = False


def add_security_headers(response: Response) -> Response:
    response.headers.setdefault('Cache-Control', 'no-store')
    response.headers.setdefault('X-Content-Type-Options', 'nosniff')
    response.headers.setdefault('X-Frame-Options', 'DENY')
    response.headers.setdefault('Referrer-Policy', 'no-referrer')
    return response


HEART_FEATURES = [
    'age',
    'sex',
    'cp',
    'trestbps',
    'chol',
    'fbs',
    'restecg',
    'thalach',
    'exang',
    'oldpeak',
    'slope',
    'ca',
    'thal',
]


class HeartDiseaseFeatures(BaseModel):
    model_config = ConfigDict(extra='forbid')

    age: FiniteFloat = Field(ge=18, le=120, description='Age in years')
    sex: int = Field(strict=True, ge=0, le=1, description='Sex encoding used by the training dataset')
    cp: int = Field(strict=True, ge=0, le=3, description='Chest pain type')
    trestbps: FiniteFloat = Field(ge=40, le=300, description='Resting blood pressure')
    chol: FiniteFloat = Field(ge=50, le=1000, description='Serum cholesterol')
    fbs: int = Field(strict=True, ge=0, le=1, description='Fasting blood sugar indicator')
    restecg: int = Field(strict=True, ge=0, le=2, description='Resting electrocardiographic result')
    thalach: FiniteFloat = Field(ge=20, le=300, description='Maximum heart rate achieved')
    exang: int = Field(strict=True, ge=0, le=1, description='Exercise-induced angina indicator')
    oldpeak: FiniteFloat = Field(ge=-10, le=20, description='ST depression induced by exercise')
    slope: int = Field(strict=True, ge=0, le=2, description='Slope of the peak exercise ST segment')
    ca: int = Field(strict=True, ge=0, le=4, description='Number of major vessels')
    thal: int = Field(strict=True, ge=0, le=3, description='Thalassemia value')


async def require_api_key(
    request: Request,
    api_key: str | None = Security(API_KEY_HEADER),
) -> None:
    expected_api_key = request.app.state.api_key
    if api_key is None or not hmac.compare_digest(api_key, expected_api_key):
        raise HTTPException(status_code=401, detail='Invalid or missing API key')


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    api_key = os.environ.get('API_KEY', '')
    if len(api_key) < MIN_API_KEY_LENGTH:
        raise RuntimeError(
            f'API_KEY must be configured with at least {MIN_API_KEY_LENGTH} characters.'
        )

    if not MODEL_PATH.is_file():
        raise RuntimeError(
            f'Model artifact not found at {MODEL_PATH}. Run train.py first.'
        )
    if not METRICS_PATH.is_file():
        raise RuntimeError(
            f'Model metadata not found at {METRICS_PATH}. Run train.py first.'
        )

    model = joblib.load(MODEL_PATH)
    with METRICS_PATH.open(encoding='utf-8') as file:
        metadata = json.load(file)

    if metadata.get('feature_names') != HEART_FEATURES:
        raise RuntimeError(
            'Model feature order does not match the API input schema. Run train.py again.'
        )

    app.state.model = model
    app.state.metadata = metadata
    app.state.api_key = api_key
    MODEL_LOADED.set(1)
    logger.info(
        'Model artifact loaded',
        extra={
            'event': 'model_loaded',
            'model_name': metadata['model_name'],
            'sklearn_version': sklearn_version,
        },
    )
    yield


app = FastAPI(
    title='Heart Disease Prediction API',
    description='Predicts the heart disease target using the trained model artifact.',
    version='1.0.0',
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def handle_validation_error(
    request: Request,
    error: RequestValidationError,
) -> JSONResponse:
    errors = [
        {
            'loc': item['loc'],
            'msg': item['msg'],
            'type': item['type'],
        }
        for item in error.errors()
    ]
    return JSONResponse(status_code=422, content={'detail': errors})


@app.middleware('http')
async def log_and_measure_requests(
    request: Request,
    call_next: RequestResponseEndpoint,
) -> Response:
    if request.url.path == '/metrics':
        return await call_next(request)

    if request.url.path == '/predict':
        content_length = request.headers.get('content-length')
        if content_length is None:
            return add_security_headers(
                JSONResponse(
                    status_code=411,
                    content={'detail': 'Content-Length header is required'},
                )
            )
        try:
            request_size = int(content_length)
        except ValueError:
            return add_security_headers(
                JSONResponse(
                    status_code=400,
                    content={'detail': 'Invalid Content-Length header'},
                )
            )
        if request_size < 0:
            return add_security_headers(
                JSONResponse(
                    status_code=400,
                    content={'detail': 'Invalid Content-Length header'},
                )
            )
        if request_size > MAX_REQUEST_BYTES:
            return add_security_headers(
                JSONResponse(
                    status_code=413,
                    content={'detail': 'Request body exceeds the 16 KiB limit'},
                )
            )

    started_at = perf_counter()
    status_code = 500
    method = request.method
    try:
        response = await call_next(request)
        status_code = response.status_code
        add_security_headers(response)
        return response
    except Exception:
        logger.exception(
            'Request failed',
            extra={
                'event': 'request_failed',
                'method': method,
                'path': request.url.path,
                'status_code': status_code,
            },
        )
        raise
    finally:
        route = request.scope.get('route')
        path = getattr(route, 'path', 'unmatched')
        duration = perf_counter() - started_at
        HTTP_REQUESTS.labels(method, path, str(status_code)).inc()
        HTTP_REQUEST_DURATION.labels(method, path).observe(duration)
        logger.info(
            'HTTP request completed',
            extra={
                'event': 'http_request',
                'method': method,
                'path': path,
                'status_code': status_code,
                'duration_seconds': round(duration, 6),
            },
        )


@app.get('/metrics', include_in_schema=False)
def prometheus_metrics() -> Response:
    return add_security_headers(
        Response(
            content=generate_latest(),
            headers={'Content-Type': CONTENT_TYPE_LATEST},
        )
    )


@app.get('/health')
def health_check() -> dict[str, str]:
    return {'status': 'ok'}


@app.get('/ready')
def readiness_check(request: Request) -> dict[str, str]:
    if not getattr(request.app.state, 'model', None):
        raise HTTPException(status_code=503, detail='Model is not loaded')
    return {'status': 'ready'}


@app.get('/model-info', dependencies=[Depends(require_api_key)])
def model_info(request: Request) -> dict[str, object]:
    metadata = request.app.state.metadata
    return {
        'model_name': metadata['model_name'],
        'best_cv_score': metadata['best_cv_score'],
        'test_accuracy': metadata['test_accuracy'],
        'best_params': metadata['best_params'],
    }


@app.post('/predict', dependencies=[Depends(require_api_key)])
def predict(features: HeartDiseaseFeatures, request: Request) -> dict[str, object]:
    values = features.model_dump()
    model_input = pd.DataFrame(
        [[values[name] for name in HEART_FEATURES]],
        columns=HEART_FEATURES,
    )
    model = request.app.state.model

    try:
        predicted_value = model.predict(model_input)[0]
        if predicted_value not in (0, 1):
            raise RuntimeError('Model returned an unsupported prediction class')
        prediction = int(predicted_value)
        response: dict[str, object] = {
            'prediction': prediction,
            'prediction_label': 'heart disease' if prediction == 1 else 'no heart disease',
        }

        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(model_input)[0]
            classes = list(model.classes_)
            if len(probabilities) != len(classes):
                raise RuntimeError('Model returned an invalid probability vector')
            try:
                probability_values = [float(value) for value in probabilities]
            except (TypeError, ValueError) as error:
                raise RuntimeError('Model returned invalid probabilities') from error
            if any(
                not math.isfinite(value) or value < 0 or value > 1
                for value in probability_values
            ) or not math.isclose(
                sum(probability_values),
                1.0,
                rel_tol=1e-6,
                abs_tol=1e-6,
            ):
                raise RuntimeError('Model returned invalid probabilities')
            if 1 in classes:
                response['heart_disease_probability'] = probability_values[
                    classes.index(1)
                ]
    except Exception as error:
        PREDICTIONS.labels(status='error').inc()
        logger.exception(
            'Prediction failed',
            extra={
                'event': 'prediction_failed',
                'error_type': type(error).__name__,
            },
        )
        if not isinstance(error, (ValueError, TypeError)):
            raise HTTPException(
                status_code=500,
                detail='Prediction failed',
            ) from error
        raise HTTPException(
            status_code=422,
            detail='Feature values are not accepted by the model',
        ) from error

    PREDICTIONS.labels(status='success').inc()
    logger.info('Prediction completed', extra={'event': 'prediction_completed'})
    return response
