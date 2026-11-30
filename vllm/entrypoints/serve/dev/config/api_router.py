# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dev endpoints that replace start-up parameters on a running engine.

A replacement drains the engine, rebuilds whatever the new value invalidates,
and reports what happened. Refusing to run on a non-empty engine is deliberate:
the buffers that get rebuilt hold in-flight request state.
"""

import json
from http import HTTPStatus

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from vllm.dev.params import PARAMS, dev_config_enabled
from vllm.dev.rebuild import describe as describe_groups
from vllm.engine.protocol import EngineClient
from vllm.logger import init_logger

logger = init_logger(__name__)

router = APIRouter()


def engine_client(request: Request) -> EngineClient:
    return request.app.state.engine_client


def _require_enabled() -> None:
    if not dev_config_enabled():
        raise HTTPException(
            status_code=HTTPStatus.NOT_FOUND.value,
            detail="VLLM_DEV_CONFIG is not enabled",
        )


@router.get("/dev/config")
async def get_config(raw_request: Request) -> JSONResponse:
    """Parameter values in force, plus what may be replaced."""
    _require_enabled()
    current = await engine_client(raw_request).dev_get_params()
    described = {
        name: {"scope": p.scope, "rebuild": p.rebuild, "doc": p.doc}
        for name, p in PARAMS.items()
    }
    return JSONResponse(
        content={
            "current": current,
            "replaceable": described,
            "groups": describe_groups(),
        }
    )


@router.post("/dev/config")
async def set_config(raw_request: Request) -> JSONResponse:
    """Replace parameters. Body: `params` (name to value), `wait_empty`."""
    _require_enabled()
    try:
        body = await raw_request.json()
    except json.JSONDecodeError as e:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=f"JSON decode error: {e}",
        ) from e
    if not isinstance(body, dict):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail="Request body must be a JSON object",
        )
    params = body.get("params")
    if not isinstance(params, dict) or not params:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail="params must be a non-empty object",
        )
    try:
        result = await engine_client(raw_request).dev_apply_params(
            params,
            wait_empty=bool(body.get("wait_empty", True)),
            dry_run=bool(body.get("dry_run", False)),
        )
    except (KeyError, ValueError) as e:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value, detail=str(e)
        ) from e
    return JSONResponse(content=result)


def attach_router(app: FastAPI) -> None:
    app.include_router(router)
