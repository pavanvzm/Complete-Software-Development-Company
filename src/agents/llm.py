"""Shared LLM helper for all agent nodes.

Wraps ``litellm.completion`` with a thin helper that handles model
selection from environment variables and provides a consistent interface
for structured-output calls.
"""

from __future__ import annotations

import os
from typing import TypeVar

from litellm import completion
from pydantic import BaseModel

# The model to use can be overridden per-call, but defaults to the env var.
_DEFAULT_MODEL = "gpt-4o"

T = TypeVar("T", bound=BaseModel)


def get_model_name() -> str:
    """Return the model identifier from the environment or the default."""
    return os.environ.get("LITELLM_MODEL", _DEFAULT_MODEL)


def llm_structured(
    system_prompt: str,
    user_prompt: str,
    response_format: type[T],
    model: str | None = None,
) -> T:
    """Call the LLM and return a validated Pydantic instance.

    Parameters
    ----------
    system_prompt:
        The system / role prompt.
    user_prompt:
        The user message.
    response_format:
        A Pydantic ``BaseModel`` subclass to enforce structured output.
    model:
        Override the default model (useful for testing).

    Returns
    -------
    T
        A validated instance of *response_format*.
    """
    resolved_model = model or get_model_name()

    response = completion(
        model=resolved_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format=response_format,
    )

    # litellm places the parsed Pydantic object on .message.parsed
    parsed = response.choices[0].message.parsed  # type: ignore[union-attr]
    if parsed is None:
        raise RuntimeError(
            "LLM returned no parsed structured output. "
            f"Model: {resolved_model}, format: {response_format.__name__}"
        )
    return parsed  # type: ignore[return-value]
