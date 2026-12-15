"""FastAPI ML microservice exposing contract-aligned endpoints for Backend & Frontend."""

from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

try:
    from .adapters import (
        predict_for_backend,
        predict_for_frontend,
        simulate_for_backend,
        simulate_for_frontend,
    )
    from .digital_twin import (
        analyze_stress_patterns,
        predict_stress,
        update_digital_twin,
    )
    from .explain import explain_prediction, get_global_feature_importance
    from .what_if import recommend_what_if_improvements, what_if_simulation
except ImportError:
    from adapters import (
        predict_for_backend,
        predict_for_frontend,
        simulate_for_backend,
        simulate_for_frontend,
    )
    from digital_twin import (
        analyze_stress_patterns,
        predict_stress,
        update_digital_twin,
    )
    from explain import explain_prediction, get_global_feature_importance
    from what_if import recommend_what_if_improvements, what_if_simulation


class StressInput(BaseModel):
    working_hours: float = Field(ge=0, le=24)
    night_shifts: int = Field(ge=0)
    sleep_hours: float = Field(ge=0, le=24)
    workload: float = Field(ge=0, le=10)
    rest_days: int = Field(ge=0)
    fatigue: float = Field(ge=0, le=10)
    self_reported_stress: float = Field(ge=0, le=10)


class RiskResponse(BaseModel):
    risk_score: float
    risk_level: str


class BackendSimulationRequest(BaseModel):
    current: StressInput
    simulated: StressInput


class BackendSimulationResponse(BaseModel):
    current: RiskResponse
    simulated: RiskResponse
    difference: float
    change: str


class WhatIfRequest(BaseModel):
    user_data: StressInput
    changes: dict[str, Any]


class TwinUpdateRequest(StressInput):
    user_id: Optional[str] = None


class FrontendRoutineInput(BaseModel):
    sleep: float = Field(ge=0, le=12)
    work: float = Field(ge=0, le=14)
    breaks: float = Field(ge=0, le=180)
    activity: float = Field(ge=0, le=120)
    mood: Optional[float] = Field(default=3.0, ge=1, le=5)


class FrontendSimulationRequest(BaseModel):
    current: FrontendRoutineInput
    simulated: FrontendRoutineInput


app = FastAPI(
    title="Personalized Stress Digital Twin ML API",
    version="1.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"message": "Personalized Stress Digital Twin ML API is working!"}


@app.get("/health")
def health():
    return {"status": "healthy", "service": "Stress Digital Twin ML"}


@app.post("/predict", response_model=RiskResponse)
def predict_endpoint(payload: StressInput):
    try:
        return predict_for_backend(payload.model_dump())
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/predict/detailed")
def predict_detailed_endpoint(payload: StressInput):
    try:
        data = payload.model_dump()
        prediction = predict_stress(data)
        explanation = explain_prediction(data, verbose=False)
        return {
            **prediction,
            "explanation": explanation,
        }
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/simulate", response_model=BackendSimulationResponse)
def simulate_endpoint(payload: BackendSimulationRequest):
    try:
        return simulate_for_backend(
            payload.current.model_dump(),
            payload.simulated.model_dump(),
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/what-if")
def what_if_endpoint(payload: WhatIfRequest):
    try:
        user_dict = payload.user_data.model_dump()
        sim = what_if_simulation(user_dict, payload.changes, verbose=False)
        recs = recommend_what_if_improvements(user_dict)
        return {
            **sim,
            "recommendations": recs["recommendations"],
        }
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/explain")
def explain_endpoint(payload: StressInput):
    try:
        return explain_prediction(payload.model_dump(), verbose=False)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/explain/global")
def global_explain_endpoint():
    try:
        return {"features": get_global_feature_importance()}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/twin/update")
def twin_update_endpoint(payload: TwinUpdateRequest):
    try:
        data = payload.model_dump(exclude={"user_id"})
        return update_digital_twin(data, user_id=payload.user_id)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/twin/{user_id}/patterns")
def twin_patterns_endpoint(user_id: str):
    try:
        resolved_id = None if user_id == "default" else user_id
        return analyze_stress_patterns(user_id=resolved_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/frontend/predict")
def frontend_predict_endpoint(payload: FrontendRoutineInput):
    try:
        return predict_for_frontend(payload.model_dump())
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/frontend/simulate")
def frontend_simulate_endpoint(payload: FrontendSimulationRequest):
    try:
        return simulate_for_frontend(
            payload.current.model_dump(),
            payload.simulated.model_dump(),
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
