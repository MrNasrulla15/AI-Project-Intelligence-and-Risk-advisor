"""
Unified LLM Client Layer.
Supports Google Gemini REST and OpenAI-compatible endpoints (/v1/chat/completions)
with automated model fallback, response sanitization, and environment-driven configuration.
"""

import os
import json
import logging
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from pathlib import Path
import httpx
from dotenv import load_dotenv

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("LLMClient")

# Find and load .env from project root
_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(_ENV_PATH)


def _clean_json_markdown(raw_text: str) -> str:
    """Strips markdown code fences (e.g. ```json ... ```) from model output."""
    raw_text = raw_text.strip()
    if raw_text.startswith("```json"):
        raw_text = raw_text[7:]
    elif raw_text.startswith("```"):
        raw_text = raw_text[3:]
    if raw_text.endswith("```"):
        raw_text = raw_text[:-3]
    return raw_text.strip()


# =====================================================================
# 1. Base Client Interface
# =====================================================================

class BaseLLMClient(ABC):
    """
    Abstract Base Class for all LLM provider adapters.
    Guarantees a uniform interface across Gemini, OpenAI, Groq, Ollama, etc.
    """

    @abstractmethod
    def generate_json(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.1,
    ) -> Dict[str, Any]:
        """
        Generates a validated JSON dictionary from the model.

        Args:
            prompt (str): Grounded user prompt with retrieval context and instructions.
            system_instruction (str, optional): System role and behavioral guardrails.
            temperature (float): Sampling temperature (0.0 to 0.2 for factual extraction).

        Returns:
            Dict[str, Any]: Parsed JSON dictionary.
        """
        pass


# =====================================================================
# 2. Google Gemini REST Adapter
# =====================================================================

class GeminiClient(BaseLLMClient):
    """
    Adapter for Google Gemini Generative Language REST API.
    Supports primary model execution with automatic fallback on 503/429 errors.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        fallback_model: Optional[str] = None,
        timeout: float = 30.0,
    ):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key or self.api_key.startswith("your_"):
            raise ValueError(
                "GEMINI_API_KEY is missing or invalid in .env! "
                "Please configure a valid Google Gemini API key."
            )

        self.model_name = model_name or os.getenv("MODEL_NAME", "gemini-3.1-flash-lite")
        self.fallback_model = fallback_model or os.getenv("FALLBACK_MODEL", "gemini-3.5-flash-lite")
        self.timeout = timeout
        self.base_url = "https://generativelanguage.googleapis.com/v1beta/models"

    def _call_gemini(
        self,
        model: str,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.1,
    ) -> Dict[str, Any]:
        url = f"{self.base_url}/{model}:generateContent?key={self.api_key}"

        payload: Dict[str, Any] = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "response_mime_type": "application/json",
                "temperature": temperature,
            },
        }

        if system_instruction:
            payload["systemInstruction"] = {
                "parts": [{"text": system_instruction}]
            }

        headers = {"Content-Type": "application/json"}

        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()

        candidates = data.get("candidates", [])
        if not candidates:
            raise RuntimeError(f"Gemini API returned no candidates. Response: {data}")

        parts = candidates[0].get("content", {}).get("parts", [])
        if not parts:
            raise RuntimeError(f"Candidate content has no parts. Response: {data}")

        cleaned_text = _clean_json_markdown(parts[0].get("text", ""))
        return json.loads(cleaned_text)

    def generate_json(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.1,
    ) -> Dict[str, Any]:
        try:
            return self._call_gemini(
                model=self.model_name,
                prompt=prompt,
                system_instruction=system_instruction,
                temperature=temperature,
            )
        except Exception as primary_error:
            logger.warning(
                f"Primary model '{self.model_name}' failed: {primary_error}. "
                f"Attempting fallback to '{self.fallback_model}'..."
            )
            try:
                return self._call_gemini(
                    model=self.fallback_model,
                    prompt=prompt,
                    system_instruction=system_instruction,
                    temperature=temperature,
                )
            except Exception as fallback_error:
                logger.error(f"Fallback model '{self.fallback_model}' also failed: {fallback_error}")
                raise RuntimeError(
                    f"Gemini API failed on both primary ({self.model_name}) "
                    f"and fallback ({self.fallback_model}): {fallback_error}"
                ) from fallback_error


# Alias for backwards compatibility
GeminiLLMClient = GeminiClient


# =====================================================================
# 3. OpenAI-Compatible Adapter (OpenAI, Groq, Ollama, Together AI)
# =====================================================================

class OpenAICompatibleClient(BaseLLMClient):
    """
    Universal adapter for any OpenAI-compatible REST endpoint (/v1/chat/completions).
    Works with OpenAI, Groq, Together AI, Mistral, and local Ollama instances.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 30.0,
    ):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv("GROQ_API_KEY", "")
        self.model_name = model_name or os.getenv("MODEL_NAME", "gpt-4o-mini")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.timeout = timeout

    def generate_json(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.1,
    ) -> Dict[str, Any]:
        url = f"{self.base_url}/chat/completions"

        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model_name,
            "messages": messages,
            "response_format": {"type": "json_object"},
            "temperature": temperature,
        }

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}" if self.api_key else "",
        }

        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()

        choices = data.get("choices", [])
        if not choices:
            raise RuntimeError(f"OpenAI-compatible API returned no choices. Response: {data}")

        raw_text = choices[0].get("message", {}).get("content", "")
        cleaned_text = _clean_json_markdown(raw_text)
        return json.loads(cleaned_text)


# =====================================================================
# 4. Client Factory Method
# =====================================================================

def get_llm_client(
    provider: Optional[str] = None,
    **kwargs,
) -> BaseLLMClient:
    """
    Factory function that instantiates the appropriate LLM client adapter
    based on the LLM_PROVIDER configuration in .env.

    Supported providers:
    - 'gemini' (default): Google Gemini Generative Language API
    - 'openai', 'groq', 'ollama', 'together': OpenAI-compatible REST API

    Args:
        provider (str, optional): Explicit provider override ('gemini', 'openai', etc.).
        **kwargs: Additional provider-specific parameters (e.g. model_name, api_key).

    Returns:
        BaseLLMClient: Configured LLM adapter satisfying the BaseLLMClient contract.
    """
    selected_provider = (provider or os.getenv("LLM_PROVIDER", "gemini")).strip().lower()

    if selected_provider == "gemini":
        logger.info("Initializing LLM Adapter: GeminiClient (Google Gemini API)")
        return GeminiClient(**kwargs)
    elif selected_provider in {"openai", "groq", "ollama", "together"}:
        logger.info(f"Initializing LLM Adapter: OpenAICompatibleClient ({selected_provider})")
        return OpenAICompatibleClient(**kwargs)
    else:
        raise ValueError(
            f"Unsupported LLM_PROVIDER '{selected_provider}' in .env! "
            f"Supported options: ['gemini', 'openai', 'groq', 'ollama', 'together']."
        )
