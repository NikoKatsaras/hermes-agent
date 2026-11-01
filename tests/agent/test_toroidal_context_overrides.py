"""Toroidal Omni-Router context length + compression threshold overrides."""

from __future__ import annotations

import pytest

from agent.auxiliary_client import (
    _compression_threshold_for_model,
    _uses_large_context_compression_threshold,
)
from agent.model_metadata import get_model_context_length


@pytest.mark.parametrize(
    "model",
    [
        "z-ai/glm-4.7",
        "nvidia/z-ai/glm-4.7",
    ],
)
def test_glm_47_nvidia_nim_context_is_131k(model: str) -> None:
    ctx = get_model_context_length(
        model,
        base_url="https://integrate.api.nvidia.com/v1",
        provider="nvidia",
    )
    assert ctx == 131072


def test_glm_47_zai_direct_context_is_200k_class() -> None:
    ctx = get_model_context_length(
        "glm-4.7",
        base_url="https://api.z.ai/api/paas/v4",
        provider="zai",
    )
    assert ctx == 204800


@pytest.mark.parametrize(
    "model",
    [
        "step-3.5-flash",
        "stepfun-ai/step-3.5-flash",
        "z-ai/glm-4.7",
        "glm-5.1",
        "mistralai/mistral-large-3-675b-instruct-2512",
        "moonshotai/Kimi-K2.5",
        "hermes-3-70b",
        "nvidia/llama-3.1-nemotron-70b-instruct",
    ],
)
def test_large_context_models_pin_compression_threshold(model: str) -> None:
    assert _uses_large_context_compression_threshold(model) is True
    assert _compression_threshold_for_model(model) == 0.85


def test_step_35_flash_context_length() -> None:
    ctx = get_model_context_length(
        "stepfun-ai/step-3.5-flash",
        base_url="https://integrate.api.nvidia.com/v1",
        provider="nvidia",
        config_context_length=262144,
    )
    assert ctx == 262144
    # Bare slug uses hardcoded fallback when API metadata is absent.
    assert get_model_context_length("step-3.5-flash") == 262144


@pytest.mark.parametrize(
    "model",
    [
        # Full Toroidal Omni-Router /v1/models catalog (port 4000)
        "Qwen/Qwen3.5-72B-Instruct",
        "anthropic/claude-sonnet-4.6",
        "deepseek-ai/DeepSeek-V3.2",
        "deepseek-chat",
        "deepseek-reasoner",
        "deepseek/deepseek-chat",
        "glm-4-9b",
        "glm-5",
        "google/gemini-3-flash-preview",
        "google/gemini-3.1-flash-lite-preview",
        "hermes-3-405b",
        "hermes-3-70b",
        "moonshotai/Kimi-K2.5",
        "nvidia/llama-3.1-nemotron-70b-instruct",
        "nvidia/llama-3.3-70b-instruct",
        "openai/gpt-5.4",
        "qwen/qwen3-plus",
        "zai-org/GLM-5.1-FP8",
    ],
)
def test_omni_router_catalog_pins_compression_threshold(model: str) -> None:
    assert _uses_large_context_compression_threshold(model) is True
    assert _compression_threshold_for_model(model) == 0.85


def test_deepseek_v32_context_not_64k() -> None:
    ctx = get_model_context_length(
        "deepseek-ai/DeepSeek-V3.2",
        base_url="https://integrate.api.nvidia.com/v1",
        provider="nvidia",
    )
    assert ctx == 128000


def test_trinity_keeps_lower_compression_threshold() -> None:
    assert _compression_threshold_for_model("trinity-large-thinking") == 0.75
    assert _uses_large_context_compression_threshold("trinity-large-thinking") is False


def test_compression_threshold_none_for_unlisted_small_models() -> None:
    assert _compression_threshold_for_model("trinity-large-preview") is None
    assert _uses_large_context_compression_threshold("trinity-large-preview") is False


@pytest.mark.parametrize(
    "model",
    [
        "zai/glm-5.3-flash",
        "glm-5.3-flash",
        "zai/glm-5.3",
        "glm-5.3",
    ],
)
def test_glm_53_flash_context_is_1m(model: str) -> None:
    ctx = get_model_context_length(
        model,
        base_url="http://localhost:4000/v1",
        provider="custom",
    )
    assert ctx == 1000000
    assert _uses_large_context_compression_threshold(model) is True
    assert _compression_threshold_for_model(model) == 0.85
