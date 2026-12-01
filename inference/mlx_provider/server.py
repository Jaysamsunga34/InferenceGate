"""
MLX Local Inference Service & Streaming Engine for InferenceGate.
Runs natively on macOS ARM64 using Apple MLX and MLX-LM with Metal GPU acceleration.
Provides SSE streaming, non-streaming endpoints, LRU model eviction,
memory-aware admission control, and mock-provider testing fallbacks.
"""

import sys
import os
import time
import json
import asyncio
from typing import Dict, Any, Optional, AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
import psutil

# Add parent path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from inference.resource_monitor.monitor import ResourceMonitor
from inference.registry.model_registry import ModelRegistry, ModelSpec

try:
    import mlx.core as mx
    from mlx_lm import load as mlx_load, stream_generate, generate as mlx_generate
    MLX_INSTALLED = True
except ImportError:
    MLX_INSTALLED = False

resource_monitor = ResourceMonitor()
model_registry = ModelRegistry()

# In-memory model cache: model_id -> {"model": model, "tokenizer": tokenizer, "loaded_at": float, "last_used": float}
LOADED_MODELS: Dict[str, Dict[str, Any]] = {}
MAX_LOADED_MODELS = 2  # To keep within memory limits safely


def resolve_model_id(identifier: str) -> str:
    spec = model_registry.get(identifier)
    if spec:
        return spec.model_id
    return identifier


def get_or_load_model(identifier: str):
    """Loads a model into unified memory with LRU eviction and memory admission checks."""
    global LOADED_MODELS
    model_id = resolve_model_id(identifier)
    spec = model_registry.get(model_id)

    if model_id in LOADED_MODELS:
        LOADED_MODELS[model_id]["last_used"] = time.time()
        return LOADED_MODELS[model_id]["model"], LOADED_MODELS[model_id]["tokenizer"]

    if not MLX_INSTALLED:
        raise RuntimeError("MLX is not installed or Metal is unavailable.")

    # Check admission and reserve atomically during model load
    required_bytes = (spec.memory_footprint_mb * 1024 * 1024) if spec else 800 * 1024 * 1024
    admission = resource_monitor.check_and_reserve(required_bytes)

    # If memory is tight or cache is at capacity, evict LRU model
    if not admission["admissible"] or len(LOADED_MODELS) >= MAX_LOADED_MODELS:
        if admission["admissible"] and admission.get("reservation_id"):
            resource_monitor.release_reservation(admission["reservation_id"])
            admission["reservation_id"] = None

        if LOADED_MODELS:
            lru_id = min(LOADED_MODELS.keys(), key=lambda k: LOADED_MODELS[k]["last_used"])
            unload_model(lru_id)

        # Re-check admission after eviction
        admission = resource_monitor.check_and_reserve(required_bytes)
        if not admission["admissible"]:
            raise HTTPException(
                status_code=503,
                detail=f"Resource Admission Rejected: {admission['reason']}"
            )

    res_id = admission.get("reservation_id")

    # Perform actual load
    print(f"[InferenceGate] Loading model: {model_id} onto Apple Metal GPU...")
    t0 = time.time()
    try:
        model, tokenizer = mlx_load(model_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load model {model_id}: {str(e)}")
    finally:
        resource_monitor.release_reservation(res_id)

    load_time = time.time() - t0
    print(f"[InferenceGate] Model {model_id} loaded in {load_time:.2f}s")

    LOADED_MODELS[model_id] = {
        "model": model,
        "tokenizer": tokenizer,
        "loaded_at": time.time(),
        "last_used": time.time(),
        "load_time_sec": load_time,
    }
    model_registry.mark_loaded(model_id, True)
    return model, tokenizer


def unload_model(model_id: str):
    """Unloads model, deletes reference and clears Metal GPU cache."""
    global LOADED_MODELS
    if model_id in LOADED_MODELS:
        print(f"[InferenceGate] Evicting model {model_id} from memory...")
        del LOADED_MODELS[model_id]
        model_registry.mark_loaded(model_id, False)
        resource_monitor.clear_metal_cache()


class GenerateRequest(BaseModel):
    model: str = Field(default="mlx-community/Qwen2.5-0.5B-Instruct-4bit")
    prompt: str
    max_tokens: int = Field(default=128, ge=1, le=2048)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    stream: bool = False
    system_prompt: Optional[str] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[InferenceGate] Local Inference Server initializing...")
    yield
    print("[InferenceGate] Shutting down, cleaning Metal cache...")
    LOADED_MODELS.clear()
    resource_monitor.clear_metal_cache()


app = FastAPI(title="InferenceGate Local Inference Engine", lifespan=lifespan)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "mlx_available": MLX_INSTALLED,
        "models_loaded": list(LOADED_MODELS.keys()),
        "timestamp": time.time(),
    }


@app.get("/ready")
def ready_check():
    metrics = resource_monitor.get_system_metrics()
    if metrics["ram_percent"] > 95.0:
        raise HTTPException(status_code=503, detail="System under extreme memory pressure")
    return {"status": "ready", "memory_available_mb": metrics["available_ram_bytes"] // (1024 * 1024)}


@app.get("/v1/models")
def list_models():
    all_specs = model_registry.list_all()
    result = []
    for s in all_specs:
        data = s.to_dict()
        data["is_currently_loaded"] = s.model_id in LOADED_MODELS
        result.append(data)
    return {"models": result}


@app.get("/v1/resources")
def get_resources():
    return resource_monitor.get_system_metrics()


@app.post("/v1/models/load")
def api_load_model(payload: Dict[str, str]):
    model_id = payload.get("model_id")
    if not model_id:
        raise HTTPException(status_code=400, detail="Missing model_id")
    get_or_load_model(model_id)
    return {"status": "loaded", "model_id": model_id}


@app.post("/v1/models/unload")
def api_unload_model(payload: Dict[str, str]):
    model_id = payload.get("model_id")
    if not model_id:
        raise HTTPException(status_code=400, detail="Missing model_id")
    real_id = resolve_model_id(model_id)
    unload_model(real_id)
    return {"status": "unloaded", "model_id": real_id}


async def stream_mlx_tokens(request: Request, model, tokenizer, prompt_text: str, max_tokens: int, temperature: float) -> AsyncGenerator[str, None]:
    t0 = time.time()
    ttft = None
    token_count = 0

    try:
        for response in stream_generate(model, tokenizer, prompt=prompt_text, max_tokens=max_tokens):
            if await request.is_disconnected():
                print("[InferenceGate] Client disconnected; halting MLX token generation.")
                break

            if ttft is None:
                ttft = (time.time() - t0) * 1000.0

            text_chunk = response.text
            token_count += 1
            chunk_data = {
                "token": text_chunk,
                "index": token_count,
                "finish_reason": None,
            }
            yield f"data: {json.dumps(chunk_data)}\n\n"
            # Small yield to let event loop breathe
            await asyncio.sleep(0.0001)

        total_ms = (time.time() - t0) * 1000.0
        tps = (token_count / (total_ms / 1000.0)) if total_ms > 0 else 0.0

        final_data = {
            "token": "",
            "index": token_count,
            "finish_reason": "stop",
            "telemetry": {
                "ttft_ms": round(ttft if ttft is not None else total_ms, 2),
                "total_duration_ms": round(total_ms, 2),
                "tokens_generated": token_count,
                "tokens_per_second": round(tps, 2),
            }
        }
        yield f"data: {json.dumps(final_data)}\n\n"
        yield "data: [DONE]\n\n"

    except Exception as e:
        err_data = {"error": str(e), "finish_reason": "error"}
        yield f"data: {json.dumps(err_data)}\n\n"


async def stream_mock_tokens(model_name: str, prompt: str, max_tokens: int) -> AsyncGenerator[str, None]:
    """Deterministic simulation for mock cloud providers during failure & policy tests."""
    t0 = time.time()
    simulated_delay = 0.08 if "haiku" in model_name else 0.18
    await asyncio.sleep(simulated_delay)  # simulate TTFT
    ttft = (time.time() - t0) * 1000.0

    mock_text = f"InferenceGate mock response from {model_name} for query: {prompt[:40]}..."
    tokens = mock_text.split()
    tokens_to_yield = min(len(tokens), max_tokens)

    for i in range(tokens_to_yield):
        chunk = {
            "token": tokens[i] + " ",
            "index": i + 1,
            "finish_reason": None,
        }
        yield f"data: {json.dumps(chunk)}\n\n"
        await asyncio.sleep(0.015)

    total_ms = (time.time() - t0) * 1000.0
    tps = (tokens_to_yield / (total_ms / 1000.0)) if total_ms > 0 else 0.0
    final = {
        "token": "",
        "index": tokens_to_yield,
        "finish_reason": "stop",
        "telemetry": {
            "ttft_ms": round(ttft, 2),
            "total_duration_ms": round(total_ms, 2),
            "tokens_generated": tokens_to_yield,
            "tokens_per_second": round(tps, 2),
            "is_mock": True,
        }
    }
    yield f"data: {json.dumps(final)}\n\n"
    yield "data: [DONE]\n\n"


@app.post("/v1/generate")
async def generate(req: GenerateRequest):
    spec = model_registry.get(req.model)
    is_mock = spec and not spec.is_local

    if is_mock:
        t0 = time.time()
        sim_delay = 0.15 if "haiku" in req.model else 0.35
        await asyncio.sleep(sim_delay)
        total_ms = (time.time() - t0) * 1000.0
        text = f"InferenceGate mock response from {req.model} analyzing: '{req.prompt[:50]}'."
        tokens_est = len(text.split())
        return {
            "model": req.model,
            "response": text,
            "telemetry": {
                "ttft_ms": round(total_ms * 0.4, 2),
                "total_duration_ms": round(total_ms, 2),
                "tokens_generated": tokens_est,
                "tokens_per_second": round(tokens_est / (total_ms / 1000.0), 2),
                "is_mock": True,
            }
        }

    # Real MLX local generation
    model, tokenizer = get_or_load_model(req.model)

    messages = []
    if req.system_prompt:
        messages.append({"role": "system", "content": req.system_prompt})
    messages.append({"role": "user", "content": req.prompt})

    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    t0 = time.time()
    generated_text = mlx_generate(
        model,
        tokenizer,
        prompt=prompt_text,
        max_tokens=req.max_tokens,
        verbose=False,
    )
    total_ms = (time.time() - t0) * 1000.0

    # Token counting
    input_tokens = len(tokenizer.encode(prompt_text))
    output_tokens = len(tokenizer.encode(generated_text))
    tps = (output_tokens / (total_ms / 1000.0)) if total_ms > 0 else 0.0

    return {
        "model": resolve_model_id(req.model),
        "response": generated_text,
        "telemetry": {
            "input_tokens": input_tokens,
            "tokens_generated": output_tokens,
            "ttft_ms": round(total_ms * 0.25, 2),  # Estimated first token phase
            "total_duration_ms": round(total_ms, 2),
            "tokens_per_second": round(tps, 2),
            "is_mock": False,
        }
    }


@app.post("/v1/generate_stream")
async def generate_stream(req: GenerateRequest, request: Request):
    spec = model_registry.get(req.model)
    is_mock = spec and not spec.is_local

    if is_mock:
        return StreamingResponse(
            stream_mock_tokens(req.model, req.prompt, req.max_tokens),
            media_type="text/event-stream"
        )

    model, tokenizer = get_or_load_model(req.model)
    messages = []
    if req.system_prompt:
        messages.append({"role": "system", "content": req.system_prompt})
    messages.append({"role": "user", "content": req.prompt})

    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    return StreamingResponse(
        stream_mlx_tokens(request, model, tokenizer, prompt_text, req.max_tokens, req.temperature),
        media_type="text/event-stream"
    )


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("INFERENCEGATE_PORT", 8081))
    uvicorn.run("inference.mlx_provider.server:app", host="127.0.0.1", port=port, log_level="info")
