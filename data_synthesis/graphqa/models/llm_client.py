"""
LLM Client Module

This module provides the interface for calling LLM APIs.
Users MUST implement their own LLM API integration.

Supported patterns:
- OpenAI-compatible APIs
- Azure OpenAI
- Google Gemini
- Self-hosted models
- Custom LLM providers
"""

import logging
import aiohttp
import asyncio
from typing import Dict, Any, Optional, List
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class BaseLLMClient(ABC):
    """
    Abstract base class for LLM clients.

    Users must implement the call_llm() method with their actual LLM API.
    """

    @abstractmethod
    async def call_llm(
        self,
        prompt: str,
        model_name: str,
        temperature: float = 0.3,
        max_tokens: int = 16384,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Call LLM API.

        Args:
            prompt: Input prompt text
            model_name: Model identifier (e.g., 'gpt_4o', 'gemini')
            temperature: Sampling temperature (0.0-1.0)
            max_tokens: Maximum tokens to generate
            **kwargs: Additional provider-specific parameters

        Returns:
            Dict with:
                - success: bool (True if call succeeded)
                - content: str (Generated text, or None if failed)
                - error: str (Error message, or None if succeeded)
                - metadata: dict (Optional: tokens used, latency, etc.)

        Example Implementation:
            ```python
            async def call_llm(self, prompt, model_name, temperature=0.3, max_tokens=16384):
                # Call your LLM API
                response = await your_llm_api.generate(
                    prompt=prompt,
                    model=model_name,
                    temperature=temperature,
                    max_tokens=max_tokens
                )

                if response.success:
                    return {
                        "success": True,
                        "content": response.text,
                        "error": None,
                        "metadata": {
                            "tokens_used": response.tokens,
                            "latency": response.latency
                        }
                    }
                else:
                    return {
                        "success": False,
                        "content": None,
                        "error": response.error_message
                    }
            ```
        """
        pass


class LLMClient(BaseLLMClient):
    """
    Default LLM client implementation.

    IMPORTANT: This is a PLACEHOLDER. You MUST replace this with your actual
    LLM API implementation.

    Integration examples:
    1. OpenAI API (GPT-4, GPT-3.5)
    2. Azure OpenAI Service
    3. Google Gemini API
    4. Anthropic Claude API
    5. Self-hosted models (vLLM, TGI, Ollama)
    6. Custom LLM endpoints
    """

    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize LLM client.

        Args:
            config: Configuration dict with LLM settings
                Example: {
                    "api_key": "your-api-key",
                    "base_url": "https://api.openai.com/v1",
                    "timeout": 60,
                    "retry_attempts": 3
                }
        """
        self.config = config or {}
        logger.info("LLMClient initialized")
        logger.warning(
            "⚠️  Default LLMClient is a placeholder. "
            "Please implement your own LLM integration in graphqa/models/llm_client.py"
        )

    async def call_llm(
        self,
        prompt: str,
        model_name: str,
        temperature: float = 0.3,
        max_tokens: int = 16384,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Placeholder LLM call implementation.

        YOU MUST IMPLEMENT THIS METHOD WITH YOUR ACTUAL LLM API.

        Args:
            prompt: Input prompt
            model_name: Model identifier
            temperature: Sampling temperature
            max_tokens: Max tokens to generate
            **kwargs: Additional parameters

        Returns:
            Result dict (see BaseLLMClient.call_llm for format)

        Implementation Steps:
        1. Get API credentials from self.config
        2. Format request according to your API's specification
        3. Make HTTP request to LLM endpoint
        4. Parse response and extract generated text
        5. Return formatted result dict

        Example Implementation:
        ```python
        async def call_llm(self, prompt, model_name, temperature=0.3, max_tokens=16384, **kwargs):
            import aiohttp

            url = self.config.get("base_url") + "/chat/completions"
            headers = {
                "Authorization": f"Bearer {self.config.get('api_key')}",
                "Content-Type": "application/json"
            }
            payload = {
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": max_tokens
            }

            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=payload, headers=headers) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        return {
                            "success": True,
                            "content": data["choices"][0]["message"]["content"],
                            "error": None
                        }
                    else:
                        error_text = await resp.text()
                        return {
                            "success": False,
                            "content": None,
                            "error": error_text
                        }
        ```
        """
        logger.error(
            f"LLMClient.call_llm() is not implemented. "
            f"Model: {model_name}, Prompt length: {len(prompt)}"
        )

        raise NotImplementedError(
            "You must implement the call_llm() method in LLMClient. "
            "See graphqa/models/llm_client.py for instructions and examples."
        )


# ============================================================================
# Example Implementations (Reference Only)
# ============================================================================

class OpenAILLMClient(BaseLLMClient):
    """
    Example LLM client for OpenAI API.

    This is a REFERENCE IMPLEMENTATION showing how to integrate OpenAI.
    You can use this as a starting point and customize as needed.
    """

    def __init__(self, api_key: str, base_url: str = "https://api.openai.com/v1"):
        """
        Initialize OpenAI client.

        Args:
            api_key: OpenAI API key
            base_url: API base URL (default: OpenAI's endpoint)
        """
        self.api_key = api_key
        self.base_url = base_url
        logger.info("OpenAILLMClient initialized")

    async def call_llm(
        self,
        prompt: str,
        model_name: str = "gpt-4",
        temperature: float = 0.3,
        max_tokens: int = 16384,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Call OpenAI API.

        Args:
            prompt: Input prompt
            model_name: OpenAI model name (e.g., 'gpt-4', 'gpt-3.5-turbo')
            temperature: Sampling temperature
            max_tokens: Max tokens to generate

        Returns:
            Result dict
        """
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens
        }

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=payload, headers=headers, timeout=aiohttp.ClientTimeout(total=60)) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        return {
                            "success": True,
                            "content": data["choices"][0]["message"]["content"],
                            "error": None,
                            "metadata": {
                                "tokens_used": data.get("usage", {}).get("total_tokens", 0)
                            }
                        }
                    else:
                        error_text = await resp.text()
                        return {
                            "success": False,
                            "content": None,
                            "error": f"HTTP {resp.status}: {error_text}"
                        }

        except asyncio.TimeoutError:
            return {
                "success": False,
                "content": None,
                "error": "Request timeout"
            }
        except Exception as e:
            return {
                "success": False,
                "content": None,
                "error": str(e)
            }


class AzureOpenAIClient(BaseLLMClient):
    """
    Example LLM client for Azure OpenAI Service.

    This is a REFERENCE IMPLEMENTATION for Azure integration.
    """

    def __init__(self, api_key: str, endpoint: str, deployment: str):
        """
        Initialize Azure OpenAI client.

        Args:
            api_key: Azure API key
            endpoint: Azure endpoint URL
            deployment: Deployment name
        """
        self.api_key = api_key
        self.endpoint = endpoint
        self.deployment = deployment
        logger.info(f"AzureOpenAIClient initialized for deployment: {deployment}")

    async def call_llm(
        self,
        prompt: str,
        model_name: str = None,  # Not used for Azure (uses deployment)
        temperature: float = 0.3,
        max_tokens: int = 16384,
        **kwargs
    ) -> Dict[str, Any]:
        """Call Azure OpenAI API."""
        url = f"{self.endpoint}/openai/deployments/{self.deployment}/chat/completions?api-version=2024-02-15"
        headers = {
            "api-key": self.api_key,
            "Content-Type": "application/json"
        }
        payload = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens
        }

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=payload, headers=headers, timeout=aiohttp.ClientTimeout(total=60)) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        return {
                            "success": True,
                            "content": data["choices"][0]["message"]["content"],
                            "error": None
                        }
                    else:
                        error_text = await resp.text()
                        return {
                            "success": False,
                            "content": None,
                            "error": f"HTTP {resp.status}: {error_text}"
                        }

        except Exception as e:
            return {
                "success": False,
                "content": None,
                "error": str(e)
            }


class SelfHostedLLMClient(BaseLLMClient):
    """
    Example LLM client for self-hosted models.

    Compatible with:
    - vLLM
    - Text Generation Inference (TGI)
    - Ollama
    - LocalAI
    - Any OpenAI-compatible API
    """

    def __init__(self, endpoint: str, model_name: str = "default"):
        """
        Initialize self-hosted model client.

        Args:
            endpoint: Model endpoint URL
            model_name: Model identifier
        """
        self.endpoint = endpoint
        self.model_name = model_name
        logger.info(f"SelfHostedLLMClient initialized: {endpoint}")

    async def call_llm(
        self,
        prompt: str,
        model_name: str = None,
        temperature: float = 0.3,
        max_tokens: int = 16384,
        **kwargs
    ) -> Dict[str, Any]:
        """Call self-hosted model API."""
        # Use provided model_name or fallback to instance default
        model = model_name or self.model_name

        # Try OpenAI-compatible format first
        url = f"{self.endpoint}/v1/completions"
        payload = {
            "model": model,
            "prompt": prompt,
            "temperature": temperature,
            "max_tokens": max_tokens
        }

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=120)) as resp:
                    if resp.status == 200:
                        data = await resp.json()

                        # Try different response formats
                        if "choices" in data:
                            content = data["choices"][0].get("text") or data["choices"][0].get("message", {}).get("content")
                        elif "text" in data:
                            content = data["text"]
                        else:
                            content = str(data)

                        return {
                            "success": True,
                            "content": content,
                            "error": None
                        }
                    else:
                        error_text = await resp.text()
                        return {
                            "success": False,
                            "content": None,
                            "error": f"HTTP {resp.status}: {error_text}"
                        }

        except Exception as e:
            return {
                "success": False,
                "content": None,
                "error": str(e)
            }


# ============================================================================
# Mock LLM Client (For Testing Only)
# ============================================================================

class MockLLMClient(BaseLLMClient):
    """
    Mock LLM client for testing.

    Returns predefined responses. DO NOT use in production.
    """

    async def call_llm(
        self,
        prompt: str,
        model_name: str,
        temperature: float = 0.3,
        max_tokens: int = 16384,
        **kwargs
    ) -> Dict[str, Any]:
        """Returns mock response for testing."""
        logger.debug(f"MockLLMClient: model={model_name}, prompt_length={len(prompt)}")

        # Simulate network delay
        await asyncio.sleep(0.1)

        return {
            "success": True,
            "content": "This is a mock LLM response for testing purposes.",
            "error": None,
            "metadata": {
                "tokens_used": 50,
                "model": model_name
            }
        }
