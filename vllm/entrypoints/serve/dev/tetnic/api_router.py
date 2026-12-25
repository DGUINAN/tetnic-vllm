# SPDX-License-Identifier: Apache-2.0
"""tetnic live scheduler controls (dev mode only), 2026-10-02.

GET  /tetnic/scheduler           current adaptive-chunk settings + stats
POST /tetnic/scheduler {json}    change settings live, e.g.
     {"enabled": true, "busy": 3296, "stall_s": 3}
POST /tetnic/blocks/list {"tokens": [ids]}   the KV-cache blocks held for that token prefix (hashes, block ids per
     group, cached prefix length) - the token-block API's list step (EngineCore.tetnic_list_blocks)
Design: progress-reports/2026-10-02-adaptive-chunk-design.md.
"""

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse

from vllm.logger import init_logger

logger = init_logger(__name__)

router = APIRouter()


async def _call(raw_request: Request, updates: dict | None):
    client = raw_request.app.state.engine_client
    try:
        result = await client.engine_core.call_utility_async(
            "tetnic_scheduler", updates
        )
    except Exception as e:  # unknown key, bad value
        return JSONResponse(status_code=400, content={"error": repr(e)})
    return JSONResponse(content=result)


@router.get("/tetnic/scheduler")
async def get_scheduler(raw_request: Request):
    return await _call(raw_request, None)


@router.post("/tetnic/scheduler")
async def set_scheduler(raw_request: Request):
    try:
        updates = await raw_request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"error": "body must be JSON"})
    if not isinstance(updates, dict) or not updates:
        return JSONResponse(status_code=400, content={"error": "body must be a non-empty object"})
    logger.info("POST /tetnic/scheduler %s", updates)
    return await _call(raw_request, updates)


@router.post("/tetnic/blocks/list")
async def list_blocks(raw_request: Request):
    try:
        body = await raw_request.json()
        tokens = [int(t) for t in body["tokens"]]
    except Exception:
        return JSONResponse(status_code=400, content={"error": "body must be {\"tokens\": [int, ...]}"})
    client = raw_request.app.state.engine_client
    try:
        result = await client.engine_core.call_utility_async("tetnic_list_blocks", tokens)
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": repr(e)})
    return JSONResponse(content=result)


@router.post("/tetnic/blocks/extract")
async def extract_blocks(raw_request: Request):
    """{"tokens": [...]} -> the cached prefix's blocks with their KV payload (base64) and per-layer layout."""
    import base64  # noqa: PLC0415

    try:
        body = await raw_request.json()
        tokens = [int(t) for t in body["tokens"]]
    except Exception:
        return JSONResponse(status_code=400, content={"error": "body must be {\"tokens\": [int, ...]}"})
    client = raw_request.app.state.engine_client
    try:
        r = await client.engine_core.call_utility_async("tetnic_extract_blocks", tokens)
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": repr(e)})
    if "payload" in r:
        r["payload_bytes"] = len(r["payload"])
        r["payload"] = base64.b64encode(r["payload"]).decode()
    return JSONResponse(content=r)


@router.post("/tetnic/blocks/insert")
async def insert_blocks(raw_request: Request):
    """{"tokens", "num_blocks", "layers", "payload" (base64)} (from an extract response) -> the
    engine holds those blocks in its prefix cache."""
    import base64  # noqa: PLC0415

    try:
        body = await raw_request.json()
        tokens = [int(t) for t in body["tokens"]]
        num_blocks = int(body["num_blocks"])
        layers = body["layers"]
        payload = base64.b64decode(body["payload"])
    except Exception:
        return JSONResponse(status_code=400, content={"error": "body must be {tokens, num_blocks, layers, payload(base64)}"})
    client = raw_request.app.state.engine_client
    try:
        r = await client.engine_core.call_utility_async("tetnic_insert_blocks", tokens, num_blocks, layers, payload)
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": repr(e)})
    return JSONResponse(content=r)


def attach_router(app: FastAPI):
    app.include_router(router)
