from __future__ import annotations

import os
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from fraud_env.env import AdaptivePhishingFraudEnv
from fraud_env.models import Action


class StepRequest(BaseModel):
    action: int | None = None
    label: int | None = None


app = FastAPI(title="Adaptive Phishing & Fraud Detection OpenEnv")
ENV = AdaptivePhishingFraudEnv(task_name=os.getenv("DEFAULT_TASK", "easy"))
ENV.reset()


@app.get("/")
def root() -> dict[str, str]:
    return {"status": "ok", "env": "adaptive-phishing-fraud-detection"}


@app.post("/reset")
def reset(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    task_name = (payload or {}).get("task_name")
    obs = ENV.reset(task_name=task_name)
    return obs.model_dump()


@app.post("/step")
def step(req: StepRequest) -> dict[str, Any]:
    value = req.action if req.action is not None else req.label
    if value is None:
        raise HTTPException(status_code=400, detail="Either action or label must be provided")
    result = ENV.step(Action(label=value))
    return result.model_dump()


@app.get("/state")
def state() -> dict[str, Any]:
    return ENV.state().model_dump()


def run() -> None:
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "7860"))
    uvicorn.run("server.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    run()
