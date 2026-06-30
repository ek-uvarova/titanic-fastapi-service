import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.model_service import ModelService
from app.schemas import PredictRequest, PredictResponse


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Titanic Survival Prediction API",
    description="ML-сервис для предсказания выживания пассажира Titanic",
    version="1.0.0",
)

model_service = ModelService("artifacts/model.joblib")


@app.on_event("startup")
def startup_event():
    try:
        model_service.load_model()
    except Exception:
        logger.exception("Failed to load ML model")


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
):
    errors = []

    for error in exc.errors():
        field = ".".join(str(x) for x in error["loc"][1:])
        errors.append({
            "field": field,
            "message": error["msg"],
        })

    return JSONResponse(
        status_code=400,
        content={
            "message": "Validation failed",
            "errors": errors,
        },
    )


@app.get("/health")
def health():
    return {"status": "OK"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    try:
        logger.info("Prediction request: %s", request.model_dump())

        prediction = model_service.predict(
            pclass=request.pclass,
            sex=request.sex,
            age=request.age,
            fare=request.fare,
        )

        logger.info("Prediction result: %s", prediction)

        return PredictResponse(
            survived=bool(prediction),
            prediction=prediction,
        )

    except RuntimeError as error:
        logger.exception("Model is not available")
        raise HTTPException(status_code=500, detail=str(error))

    except Exception:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed")