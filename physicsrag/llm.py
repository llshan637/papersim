"""Provider-agnostic LLM client backed by litellm.

Supports any model/provider that litellm supports:
  "gpt-4o"                                  → OpenAI
  "anthropic/claude-sonnet-4-20250514"                → Anthropic
  "ollama/llama3"                           → local Ollama
  "together_ai/meta-llama/Llama-3-70b"     → Together AI

API keys are read from environment variables:
  OPENAI_API_KEY, ANTHROPIC_API_KEY, etc.

Usage:
    from physicsrag.llm import LLMClient

    client = LLMClient()
    response = client.chat.completions.create(
        model="anthropic/claude-sonnet-4-20250514",
        messages=[{"role": "user", "content": "Hello"}],
    )
    print(response.choices[0].message.content)
"""

import json
from typing import Any

import litellm
from pydantic import BaseModel

# Suppress litellm's verbose debug output
litellm.suppress_debug_info = True


class _Completions:
    """Mimics openai.chat.completions with litellm backend."""

    def create(self, **kwargs) -> Any:
        """Route to litellm.completion(). Returns OpenAI-compatible response."""
        return litellm.completion(**kwargs)

    def parse(self, response_format=None, **kwargs) -> Any:
        """Structured output via JSON mode + Pydantic parsing.

        Drop-in replacement for openai.beta.chat.completions.parse().
        Works with any provider by injecting the JSON schema into the prompt
        and using JSON mode instead of provider-specific structured output.
        """
        if response_format is None or not (
            isinstance(response_format, type) and issubclass(response_format, BaseModel)
        ):
            return self.create(**kwargs)

        schema = response_format.model_json_schema()
        schema_instruction = (
            "\n\nYou MUST respond with a JSON object matching this schema:\n"
            f"{json.dumps(schema, indent=2)}"
        )

        messages = list(kwargs.pop("messages", []))
        if messages and messages[-1]["role"] == "user":
            messages[-1] = {
                **messages[-1],
                "content": messages[-1]["content"] + schema_instruction,
            }

        response = litellm.completion(
            messages=messages,
            response_format={"type": "json_object"},
            **kwargs,
        )

        content = response.choices[0].message.content
        parsed = response_format.model_validate_json(content)

        # Attach .parsed to the message for compatibility with OpenAI's API
        response.choices[0].message.parsed = parsed
        response.choices[0].message.refusal = None
        return response


class _Beta:
    """Mimics openai.beta namespace."""

    def __init__(self):
        self.chat = _BetaChat()


class _BetaChat:
    def __init__(self):
        self.completions = _Completions()


class _Chat:
    def __init__(self):
        self.completions = _Completions()


class LLMClient:
    """Drop-in replacement for openai.OpenAI() that routes through litellm.

    Provides the same interface:
        client.chat.completions.create(model=..., messages=..., **kwargs)
        client.beta.chat.completions.parse(model=..., messages=..., response_format=Model)

    But works with any LLM provider supported by litellm.
    """

    def __init__(self, **kwargs):
        self.chat = _Chat()
        self.beta = _Beta()
