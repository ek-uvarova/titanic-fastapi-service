from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    pclass: int = Field(..., ge=1, le=3)
    sex: str = Field(..., pattern="^(male|female)$")
    age: float = Field(..., ge=0, le=120)
    fare: float = Field(..., ge=0)


class PredictResponse(BaseModel):
    survived: bool
    prediction: int