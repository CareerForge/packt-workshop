"""Multi-provider LLM client for RAG generation.

Supports:
- OpenAI (GPT-4, GPT-4o, GPT-3.5)
- Anthropic (Claude 3.5, Claude 3)
- Google (Gemini 1.5, Gemini 2.0)
"""

import os
from dataclasses import dataclass
from enum import Enum
from typing import AsyncGenerator, Optional

from loguru import logger


class LLMProvider(str, Enum):
    """Supported LLM providers."""

    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"


@dataclass
class LLMResponse:
    """Response from an LLM."""

    content: str
    model: str
    provider: LLMProvider
    input_tokens: int = 0
    output_tokens: int = 0


# Default models for each provider
DEFAULT_MODELS = {
    LLMProvider.OPENAI: "gpt-4o",
    LLMProvider.ANTHROPIC: "claude-sonnet-4-20250514",
    LLMProvider.GOOGLE: "gemini-2.0-flash",
}


class LLMClient:
    """Unified client for multiple LLM providers."""

    def __init__(
        self,
        provider: LLMProvider = LLMProvider.OPENAI,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ):
        """Initialize LLM client.

        Args:
            provider: Which LLM provider to use
            model: Model name (uses provider default if None)
            api_key: API key (uses env var if None)
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
        """
        self.provider = provider
        self.model = model or DEFAULT_MODELS[provider]
        self.temperature = temperature
        self.max_tokens = max_tokens

        # Get API key
        self.api_key = api_key or self._get_api_key()

        # Initialize provider client lazily
        self._client = None

    def _get_api_key(self) -> str:
        """Get API key from environment."""
        env_vars = {
            LLMProvider.OPENAI: "OPENAI_API_KEY",
            LLMProvider.ANTHROPIC: "ANTHROPIC_API_KEY",
            LLMProvider.GOOGLE: "GOOGLE_API_KEY",
        }
        env_var = env_vars[self.provider]
        key = os.getenv(env_var)
        if not key:
            raise ValueError(f"API key not found. Set {env_var} environment variable.")
        return key

    def _get_client(self):
        """Get or create the provider client."""
        if self._client is not None:
            return self._client

        if self.provider == LLMProvider.OPENAI:
            from openai import OpenAI

            self._client = OpenAI(api_key=self.api_key)
        elif self.provider == LLMProvider.ANTHROPIC:
            from anthropic import Anthropic

            self._client = Anthropic(api_key=self.api_key)
        elif self.provider == LLMProvider.GOOGLE:
            import google.generativeai as genai

            genai.configure(api_key=self.api_key)
            self._client = genai

        return self._client

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        """Generate a response from the LLM.

        Args:
            prompt: User prompt
            system_prompt: Optional system instructions
            temperature: Override default temperature
            max_tokens: Override default max tokens

        Returns:
            LLMResponse with generated content
        """
        temp = temperature if temperature is not None else self.temperature
        tokens = max_tokens or self.max_tokens

        if self.provider == LLMProvider.OPENAI:
            return self._generate_openai(prompt, system_prompt, temp, tokens)
        elif self.provider == LLMProvider.ANTHROPIC:
            return self._generate_anthropic(prompt, system_prompt, temp, tokens)
        elif self.provider == LLMProvider.GOOGLE:
            return self._generate_google(prompt, system_prompt, temp, tokens)
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")

    def _generate_openai(
        self,
        prompt: str,
        system_prompt: Optional[str],
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        """Generate using OpenAI."""
        client = self._get_client()

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        return LLMResponse(
            content=response.choices[0].message.content,
            model=self.model,
            provider=self.provider,
            input_tokens=response.usage.prompt_tokens if response.usage else 0,
            output_tokens=response.usage.completion_tokens if response.usage else 0,
        )

    def _generate_anthropic(
        self,
        prompt: str,
        system_prompt: Optional[str],
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        """Generate using Anthropic Claude."""
        client = self._get_client()

        kwargs = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt:
            kwargs["system"] = system_prompt

        response = client.messages.create(**kwargs)

        return LLMResponse(
            content=response.content[0].text,
            model=self.model,
            provider=self.provider,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )

    def _generate_google(
        self,
        prompt: str,
        system_prompt: Optional[str],
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        """Generate using Google Gemini."""
        genai = self._get_client()

        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"

        model = genai.GenerativeModel(self.model)
        response = model.generate_content(
            full_prompt,
            generation_config=genai.types.GenerationConfig(
                max_output_tokens=max_tokens,
                temperature=temperature,
            ),
        )

        return LLMResponse(
            content=response.text,
            model=self.model,
            provider=self.provider,
        )

    async def agenerate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        """Async version of generate."""
        import asyncio

        # Run sync version in thread pool (simple approach)
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: self.generate(prompt, system_prompt, temperature, max_tokens),
        )

    async def stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
    ) -> AsyncGenerator[str, None]:
        """Stream response chunks.

        Yields:
            Response text chunks as they arrive
        """
        if self.provider == LLMProvider.OPENAI:
            async for chunk in self._stream_openai(prompt, system_prompt):
                yield chunk
        elif self.provider == LLMProvider.ANTHROPIC:
            async for chunk in self._stream_anthropic(prompt, system_prompt):
                yield chunk
        elif self.provider == LLMProvider.GOOGLE:
            async for chunk in self._stream_google(prompt, system_prompt):
                yield chunk

    async def _stream_openai(
        self, prompt: str, system_prompt: Optional[str]
    ) -> AsyncGenerator[str, None]:
        """Stream from OpenAI."""
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=self.api_key)

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        stream = await client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=True,
        )

        async for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    async def _stream_anthropic(
        self, prompt: str, system_prompt: Optional[str]
    ) -> AsyncGenerator[str, None]:
        """Stream from Anthropic."""
        from anthropic import AsyncAnthropic

        client = AsyncAnthropic(api_key=self.api_key)

        kwargs = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt:
            kwargs["system"] = system_prompt

        async with client.messages.stream(**kwargs) as stream:
            async for text in stream.text_stream:
                yield text

    async def _stream_google(
        self, prompt: str, system_prompt: Optional[str]
    ) -> AsyncGenerator[str, None]:
        """Stream from Google (sync wrapper)."""
        genai = self._get_client()

        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"

        model = genai.GenerativeModel(self.model)
        response = model.generate_content(
            full_prompt,
            generation_config=genai.types.GenerationConfig(
                max_output_tokens=self.max_tokens,
                temperature=self.temperature,
            ),
            stream=True,
        )

        for chunk in response:
            if chunk.text:
                yield chunk.text


# Convenience functions
def create_llm(
    provider: str = "openai",
    model: Optional[str] = None,
) -> LLMClient:
    """Create an LLM client.

    Args:
        provider: "openai", "anthropic", or "google"
        model: Model name (uses default if None)

    Returns:
        Configured LLMClient
    """
    provider_enum = LLMProvider(provider.lower())
    return LLMClient(provider=provider_enum, model=model)


def generate(
    prompt: str,
    provider: str = "openai",
    model: Optional[str] = None,
    system_prompt: Optional[str] = None,
) -> str:
    """Quick function to generate a response.

    Args:
        prompt: User prompt
        provider: LLM provider
        model: Model name
        system_prompt: System instructions

    Returns:
        Generated text
    """
    client = create_llm(provider, model)
    response = client.generate(prompt, system_prompt)
    return response.content
