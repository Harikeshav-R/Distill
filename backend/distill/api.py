import os
import httpx
import json
import asyncio
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from loguru import logger
from starlette.middleware.cors import CORSMiddleware

from .distill import Distill
from .schemas import CompressPromptRequest, CompareRequest

# Global instance to hold the loaded model
distill_model: Optional[Distill] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager to load the Distill model on startup 
    and clean up on shutdown.
    """
    global distill_model
    # Allow configuration via environment variables, defaulting to local paths and mps
    model_path = os.getenv("DISTILL_MODEL_PATH", "./models")
    device = os.getenv("DISTILL_DEVICE", "mps")

    logger.info(f"Loading Distill model from {model_path} on {device}...")
    try:
        distill_model = Distill(model_name=model_path, device_map=device)
        logger.info("Distill model loaded successfully.")
    except Exception as e:
        logger.error(f"Failed to load Distill model: {e}")
        # We might want to raise here to prevent app from starting if model fails
        raise e

    yield

    logger.info("Shutting down Distill app...")
    distill_model = None


app = FastAPI(lifespan=lifespan, title="Distill API")

logger.info("Adding CORS middleware for development.")
logger.trace(f"Allowed origins: {'http://localhost:8000'}")
# CORS Middleware for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/compress_prompt")
def compress_prompt_endpoint(request: CompressPromptRequest):
    """
    Endpoint to compress a prompt using the loaded Distill model.
    """
    if distill_model is None:
        raise HTTPException(status_code=503, detail="Distill model is not initialized.")

    try:
        params = request.model_dump()
        result = distill_model.compress_prompt(**params)
        return result
    except Exception as e:
        logger.error(f"Error processing request: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/compare")
async def compare_endpoint(request: CompareRequest):
    """
    Endpoint to compare original and compressed prompts using an external LLM via OpenRouter.
    """
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="OPENROUTER_API_KEY not configured on server.")

    async def get_llm_response(prompt_text: str):
        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                        "HTTP-Referer": "https://distill.ai",
                        "X-Title": "Distill",
                    },
                    json={
                        "model": request.model,
                        "messages": [{"role": "user", "content": prompt_text}],
                    },
                    timeout=30.0
                )
                response.raise_for_status()
                data = response.json()
                return data["choices"][0]["message"]["content"]
        except Exception as e:
            logger.error(f"OpenRouter error: {e}")
            raise HTTPException(status_code=502, detail=f"Error from OpenRouter: {str(e)}")

    logger.info(f"Comparing prompts using {request.model}...")
    
    try:
        # Run both requests in parallel
        original_response, compressed_response = await asyncio.gather(
            get_llm_response(request.original_prompt),
            get_llm_response(request.compressed_prompt)
        )

        return {
            "original_response": original_response,
            "compressed_response": compressed_response,
            "model": request.model
        }
    except Exception as e:
        logger.error(f"Comparison error: {e}")
        if isinstance(e, HTTPException):
            raise e
        raise HTTPException(status_code=500, detail=str(e))
