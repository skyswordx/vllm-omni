# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Weight transfer API router for vLLM-Omni.

Exposes HTTP endpoints for dynamic weight updates during RL training.
Mirrors the upstream vLLM RLHF dev API (``vllm/entrypoints/serve/dev/rlhf``)
but drives AsyncOmni's multi-stage orchestrator. The router is mounted only
when ``weight_transfer_config`` is enabled.

Payloads are backend-specific and are built by the trainer-side engine
(``WeightTransferTrainerFactory`` + ``HTTPVLLMWeightSyncClient`` in upstream
vLLM); callers should not hand-craft them. For the IPC backend the init
handshake is ``{"init_info": {"packed": false}}`` and update payloads carry
CUDA IPC handles (see ``IPCWeightTransferUpdateInfo``).
"""

import json
from http import HTTPStatus

from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.responses import JSONResponse
from vllm.logger import init_logger

logger = init_logger(__name__)

router = APIRouter()


def _get_engine_client(request: Request):
    """Extract the AsyncOmni engine client from app state."""
    return request.app.state.engine_client


@router.post("/init_weight_transfer_engine")
async def init_weight_transfer_engine(request: Request):
    """Initialize the weight transfer engine across all stages.

    Request body: ``{"init_info": <backend-specific handshake>}``, e.g.
    ``{"init_info": {"packed": false}}`` for the IPC backend (the payload
    ``IPCTrainerWeightTransferEngine.trainer_init`` ships).
    """
    try:
        body = await request.json()
    except json.JSONDecodeError as e:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="Invalid JSON format",
        ) from e

    if not isinstance(body, dict):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="Request body must be a JSON object",
        )

    init_info = body.get("init_info")
    if init_info is None:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="Missing 'init_info' in request body",
        )

    try:
        engine = _get_engine_client(request)
        await engine.init_weight_transfer_engine(init_info)
        return JSONResponse(content={"message": "Weight transfer initialized"})
    except Exception:
        logger.exception("Failed to initialize weight transfer engine")
        return JSONResponse(
            content={"error": "Failed to initialize weight transfer engine"},
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
        )


@router.post("/start_weight_update")
async def start_weight_update(request: Request):
    """Start a new weight update session across all stages.

    Accepts either an empty body (standard upstream ``HTTPVLLMWeightSyncClient``)
    or a JSON object ``{"update_id": "<token>"}`` for session-scoped abort recovery.
    """
    update_id: str | None = None
    raw_body = await request.body()
    if raw_body and raw_body.strip():
        try:
            body = json.loads(raw_body)
        except json.JSONDecodeError as e:
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST,
                detail="Invalid JSON format",
            ) from e
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST,
                detail="Request body must be a JSON object",
            )
        raw_update_id = body.get("update_id")
        if raw_update_id is not None:
            if not isinstance(raw_update_id, str) or not raw_update_id.strip():
                raise HTTPException(
                    status_code=HTTPStatus.BAD_REQUEST,
                    detail="'update_id' must be a non-empty string",
                )
            update_id = raw_update_id

    try:
        engine = _get_engine_client(request)
        info = await (
            engine.start_weight_update(update_id=update_id) if update_id is not None else engine.start_weight_update()
        )
        resp: dict[str, object] = {"message": "Weight update started"}
        if isinstance(info, dict):
            resp.update(info)
        return JSONResponse(content=resp)
    except ValueError:
        logger.warning("Invalid start_weight_update request", exc_info=True)
        return JSONResponse(
            content={"error": "Invalid start_weight_update request"}, status_code=HTTPStatus.BAD_REQUEST
        )
    except Exception:
        logger.exception("Failed to start weight update")
        return JSONResponse(
            content={"error": "Failed to start weight update"}, status_code=HTTPStatus.INTERNAL_SERVER_ERROR
        )


@router.post("/update_weights")
async def update_weights(request: Request):
    """Send one weight update chunk to all configured stages.

    Request body: ``{"update_info": <backend-specific payload>}``. The payload
    is produced by the trainer-side engine (e.g. ``IPCWeightTransferUpdateInfo``
    fields for IPC: names, dtype_names, shapes, ipc_handles) — see upstream
    ``HTTPVLLMWeightSyncClient`` for the reference client.
    """
    try:
        body = await request.json()
    except json.JSONDecodeError as e:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="Invalid JSON format",
        ) from e

    if not isinstance(body, dict):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="Request body must be a JSON object",
        )

    update_info = body.get("update_info")
    if update_info is None:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="Missing 'update_info' in request body",
        )

    try:
        engine = _get_engine_client(request)
        await engine.update_weights(update_info)
        return JSONResponse(content={"message": "Weights updated"})
    except ValueError:
        logger.warning("Invalid update_weights request", exc_info=True)
        return JSONResponse(
            content={"error": "Invalid update_weights request"},
            status_code=HTTPStatus.BAD_REQUEST,
        )
    except Exception:
        logger.exception("Failed to update weights")
        return JSONResponse(
            content={"error": "Failed to update weights"},
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
        )


@router.post("/finish_weight_update")
async def finish_weight_update(request: Request, body: dict[str, object] | None = Body(default=None)):
    """Finish the current weight update session across all stages."""
    payload = body or {}
    kwargs: dict[str, object] = {}
    if (raw_v := payload.get("weight_version")) is not None:
        if isinstance(raw_v, bool) or not isinstance(raw_v, (str, int)) or not str(raw_v).strip():
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST, detail="'weight_version' must be a non-empty string"
            )
        kwargs["weight_version"] = str(raw_v)
    if (update_id := payload.get("update_id")) is not None:
        kwargs["update_id"] = update_id
    try:
        info = await _get_engine_client(request).finish_weight_update(**kwargs)
        resp: dict[str, object] = {"message": "Weight update finished"}
        if isinstance(info, dict):
            resp.update(info)
        return JSONResponse(content=resp)
    except ValueError:
        logger.warning("Invalid finish_weight_update request", exc_info=True)
        return JSONResponse(
            content={"error": "Invalid finish_weight_update request"}, status_code=HTTPStatus.BAD_REQUEST
        )
    except Exception:
        logger.exception("Failed to finish weight update")
        return JSONResponse(
            content={"error": "Failed to finish weight update"}, status_code=HTTPStatus.INTERNAL_SERVER_ERROR
        )


@router.post("/abort_weight_update")
async def abort_weight_update(request: Request, body: dict[str, object] | None = Body(default=None)):
    update_id = body.get("update_id") if body else None
    try:
        engine = _get_engine_client(request)
        info = await (
            engine.abort_weight_update(update_id=update_id) if update_id is not None else engine.abort_weight_update()
        )
        resp: dict[str, object] = {"message": "Weight update aborted"}
        if isinstance(info, dict):
            resp.update(info)
        return JSONResponse(content=resp)
    except ValueError:
        logger.warning("Invalid abort_weight_update request", exc_info=True)
        return JSONResponse(
            content={"error": "Invalid abort_weight_update request"}, status_code=HTTPStatus.BAD_REQUEST
        )
    except Exception:
        logger.exception("Failed to abort weight update")
        return JSONResponse(
            content={"error": "Failed to abort weight update"}, status_code=HTTPStatus.INTERNAL_SERVER_ERROR
        )


@router.get("/get_weight_version")
async def get_weight_version(request: Request):
    try:
        return JSONResponse(content={"weight_version": str(await _get_engine_client(request).get_weight_version())})
    except Exception:
        logger.exception("Failed to query weight version")
        return JSONResponse(
            content={"error": "Failed to query weight version"}, status_code=HTTPStatus.INTERNAL_SERVER_ERROR
        )
