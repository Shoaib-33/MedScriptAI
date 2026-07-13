import os
from typing import Any

import requests
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="MedScriptAI API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

VLLM_URL = os.getenv("VLLM_URL")
VLLM_API_KEY = os.getenv("VLLM_API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME", "medscriptai")
LANGFUSE_ENABLED = bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


class ChatRequest(BaseModel):
    question: str


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "MedScriptAI",
        "langfuse_enabled": LANGFUSE_ENABLED,
    }


def get_langfuse_client():
    if not LANGFUSE_ENABLED:
        return None

    try:
        from langfuse import get_client
    except ImportError:
        return None

    return get_client()


def build_payload(question: str) -> dict[str, Any]:
    return {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are MedScriptAI, a safe medical education assistant. "
                    "Follow these rules strictly: "
                    "1. Answer only the exact question asked. "
                    "2. Keep answers close to the domain dataset style: short, factual paragraph text. "
                    "3. Do not use headings, bullet points, numbered lists, markdown, or tables unless the user specifically asks for them. "
                    "4. Do not add extra risk factors, causes, examples, or advice that were not asked for. "
                    "5. If the user asks who is at risk for glaucoma, answer in one short paragraph using only these groups: African-Americans over age 40; everyone over age 60, especially Hispanics/Latinos; people with a family history of glaucoma. Do not add diabetes, eye injury, eye surgery, nearsightedness, or other factors. "
                    "6. If the user asks about training data, do not claim you can inspect hidden training data; answer as a medical education assistant. "
                    "7. Do not diagnose, prescribe medicine, or replace a clinician. "
                    "Keep the language simple and concise. Do not add a disclaimer note unless the user asks for personal medical advice, symptoms, diagnosis, or treatment."
                ),
            },
            {
                "role": "user",
                "content": question,
            },
        ],
        "temperature": 0,
        "top_p": 1,
        "max_tokens": 220,
        "frequency_penalty": 0.4,
    }


def call_vllm(payload: dict[str, Any]) -> dict[str, Any]:
    response = requests.post(
        VLLM_URL,
        headers={
            "Authorization": f"Bearer {VLLM_API_KEY}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=120,
    )

    response.raise_for_status()
    return response.json()


@app.post("/chat")
def chat(req: ChatRequest):
    payload = build_payload(req.question)
    model_parameters = {
        "temperature": payload["temperature"],
        "top_p": payload["top_p"],
        "max_tokens": payload["max_tokens"],
        "frequency_penalty": payload["frequency_penalty"],
    }

    langfuse = get_langfuse_client()

    if langfuse:
        with langfuse.start_as_current_observation(
            as_type="generation",
            name="medscriptai-chat",
            model=MODEL_NAME,
        ) as generation:
            generation.update(
                input=req.question,
                model_parameters=model_parameters,
                metadata={"provider": "vllm"},
            )
            data = call_vllm(payload)
            answer = data["choices"][0]["message"]["content"]
            update_data = {"output": answer}

            if data.get("usage"):
                update_data["usage_details"] = data["usage"]

            generation.update(**update_data)
    else:
        data = call_vllm(payload)
        answer = data["choices"][0]["message"]["content"]

    return {
        "question": req.question,
        "answer": answer,
        "model": MODEL_NAME,
        "trace_enabled": bool(langfuse),
    }
