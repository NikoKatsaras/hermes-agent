"""Tests for Step 3.5 Flash per-model compression threshold override.

Step 3.5 Flash on NVIDIA NIM has a 262144-token window.  The global
compression default (0.50) fires at ~131K; this model pins 0.85 so Hermes
uses ~222K before summarization even if config.yaml still says 0.50.
"""

from __future__ import annotations

import pytest

from agent.auxiliary_client import (
    _compression_threshold_for_model,
    _is_step_35_flash,
)


@pytest.mark.parametrize(
    "model",
    [
        "step-3.5-flash",
        "stepfun-ai/step-3.5-flash",
        "StepFun-AI/Step-3.5-Flash",
        "  step-3.5-flash  ",
    ],
)
def test_is_step_35_flash_matches(model: str) -> None:
    assert _is_step_35_flash(model) is True


@pytest.mark.parametrize(
    "model",
    [
        None,
        "",
        "step-3.7-flash",
        "stepfun-ai/step-3.7-flash",
        "step-3.5",
        "step-3",
        "claude-sonnet-4.6",
        "trinity-large-thinking",
    ],
)
def test_is_step_35_flash_rejects_non_matches(model) -> None:
    assert _is_step_35_flash(model) is False


def test_compression_threshold_for_step_35_flash() -> None:
    assert _compression_threshold_for_model("step-3.5-flash") == 0.85
    assert _compression_threshold_for_model("stepfun-ai/step-3.5-flash") == 0.85


def test_compression_threshold_default_none_for_other_models() -> None:
    assert _compression_threshold_for_model(None) is None
    assert _compression_threshold_for_model("step-3") is None
    assert _compression_threshold_for_model("llama-2-7b") is None
