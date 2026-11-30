"""Regression tests for the benchmark's cost accounting.

The benchmark used to compare a per-1M-token input *rate* (the baseline's
``cost.input``) against a per-*prompt* USD estimate (``estimated_cost_usd``),
so every task reported ~99.999% savings no matter what was picked. These
tests pin the corrected contract: both sides of the comparison are per-prompt
USD estimates from ``SelectionResult.estimated_cost_usd``.
"""
from __future__ import annotations

import pytest

import benchmarks.run_benchmark as rb
from modeldirector.config import (
    Capabilities,
    Config,
    Cost,
    ModelProfile,
    PolicyConfig,
    SelectorConfig,
)
from modeldirector.models import ModelScore, SelectionResult

# --- helpers -----------------------------------------------------------------

COSTS = {"gpt5mini": 1e-5, "sonnet": 5e-4, "opus": 2e-3}  # per-prompt USD


def _make_result(selected: str = "gpt5mini",
                 estimated: dict[str, float] | None = None) -> SelectionResult:
    scores = {
        mid: ModelScore(id=mid, overall=80, explanation="test")
        for mid in (estimated or COSTS)
    }
    return SelectionResult(
        selected_model=selected,
        policy="cheapest_capable",
        scores=scores,
        reason="test",
        estimated_cost_usd=dict(estimated or COSTS),
        input_tokens=28,
    )


def _write_config(tmp_path):
    cfg = Config(
        selector=SelectorConfig(provider="openrouter", model="openai/gpt-4o-mini"),
        policy=PolicyConfig(type="cheapest_capable", threshold=80),
        models=[
            ModelProfile(id="gpt5mini", name="gpt-4o-mini", priority=1,
                         capabilities=Capabilities(reasoning=70, coding=75, context=70),
                         cost=Cost(input=0.15, output=0.60)),
            ModelProfile(id="sonnet", name="claude-3.5-sonnet", priority=2,
                         capabilities=Capabilities(reasoning=90, coding=92, context=92),
                         cost=Cost(input=3.00, output=15.00)),
            ModelProfile(id="opus", name="claude-opus-4", priority=3,
                         capabilities=Capabilities(reasoning=95, coding=95, context=99),
                         cost=Cost(input=15.00, output=75.00)),
        ],
    )
    path = tmp_path / "config.yaml"
    path.write_text(cfg.model_dump_json(exclude_none=True))
    return path


class FakeDirector:
    """Stands in for ModelDirector so no API is hit."""

    def __init__(self, config):
        self.config = config

    def select(self, prompt, **kwargs):
        return _make_result()


# --- savings accounting ------------------------------------------------------

def test_task_costs_are_per_prompt_not_rates(tmp_path, monkeypatch):
    """baseline_cost_usd must be the baseline's per-prompt USD estimate (the
    same units as selected_cost_usd), not its per-1M-token input rate."""
    monkeypatch.setattr(rb, "ModelDirector", FakeDirector)
    cfg_path = _write_config(tmp_path)

    report = rb.run_benchmark(cfg_path, "opus")

    t = report.tasks[0]
    # Per-prompt baseline estimate comes from estimated_cost_usd...
    assert t.baseline_cost_usd == pytest.approx(COSTS["opus"])
    assert t.selected_cost_usd == pytest.approx(COSTS["gpt5mini"])
    # ...so savings is a real ratio between two per-prompt costs.
    assert t.savings == pytest.approx((COSTS["opus"] - COSTS["gpt5mini"]) / COSTS["opus"])
    # The old code compared against the $15.00/1M rate and reported ~1.0
    # for every task regardless of pick.
    assert t.savings < 0.999


def test_report_rate_field_is_labelled_as_rate(tmp_path, monkeypatch):
    """The report-level baseline figure is a per-1M-token rate, not USD."""
    monkeypatch.setattr(rb, "ModelDirector", FakeDirector)
    cfg_path = _write_config(tmp_path)

    report = rb.run_benchmark(cfg_path, "opus")

    assert report.baseline_input_rate_usd_per_1m == pytest.approx(15.0)
    # The rendered header must show it as a rate too.
    text = rb.render_report(report)
    assert "$15.00/1M input" in text


def test_savings_zero_when_baseline_is_free():
    assert rb._savings_vs_baseline(chosen_cost=1e-5, baseline_cost=0.0) == 0.0


def test_savings_can_be_negative():
    # A pick that costs more than the baseline reports negative savings.
    assert rb._savings_vs_baseline(chosen_cost=4.0, baseline_cost=1.0) == pytest.approx(-3.0)


# --- percentile reporting ----------------------------------------------------

def test_p95_nearest_rank():
    # n=2: nearest-rank p95 is the max, not the min.
    assert rb._p95([1.0, 2.0]) == 2.0
    # n=30: nearest-rank p95 = 29th smallest (index 28).
    assert rb._p95([float(i) for i in range(30)]) == 28.0
    # Single sample is itself.
    assert rb._p95([5.0]) == 5.0


# --- cost_saved_vs contract --------------------------------------------------

def test_cost_saved_vs_is_not_clamped_below():
    result = SelectionResult(
        selected_model="chosen",
        policy="best_value",
        scores={"chosen": ModelScore(id="chosen", overall=50, explanation="x")},
        reason="x",
    )
    models = [
        {"id": "base", "cost": {"input": 2.0, "output": 0.0}},    # avg 1.0
        {"id": "chosen", "cost": {"input": 8.0, "output": 0.0}},  # avg 4.0
    ]
    # (1.0 - 4.0) / 1.0 = -3.0: the fraction is unbounded below.
    assert result.cost_saved_vs("base", models) == pytest.approx(-3.0)


def test_cost_saved_vs_zero_for_free_baseline():
    result = SelectionResult(
        selected_model="chosen",
        policy="best_value",
        scores={"chosen": ModelScore(id="chosen", overall=50, explanation="x")},
        reason="x",
    )
    models = [
        {"id": "base", "cost": {"input": 0.0, "output": 0.0}},
        {"id": "chosen", "cost": {"input": 8.0, "output": 0.0}},
    ]
    assert result.cost_saved_vs("base", models) == 0.0
