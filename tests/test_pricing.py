"""Tests for pricing: LiteLLM parsing, conversion, and yaml fallback."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from CostTrace.pricing import Pricer, _parse_litellm  # noqa: E402
from CostTrace.schema import Usage  # noqa: E402


def test_parse_litellm_converts_per_token_to_per_million():
    raw = {
        "sample_spec": {"input_cost_per_token": 1.0},  # must be skipped
        "gpt-4o-mini": {
            "input_cost_per_token": 1.5e-07,
            "output_cost_per_token": 6e-07,
            "cache_read_input_token_cost": 7.5e-08,
        },
        "no_price_model": {"litellm_provider": "x"},  # skipped (no costs)
    }
    models = _parse_litellm(raw)
    assert "sample_spec" not in models
    assert "no_price_model" not in models
    r = models["gpt-4o-mini"]
    assert round(r.input, 4) == 0.15
    assert round(r.output, 4) == 0.60
    assert round(r.cache_read, 4) == 0.075


def test_from_litellm_local_file(tmp_path):
    p = tmp_path / "ll.json"
    p.write_text(json.dumps({
        "gpt-4o-mini": {
            "input_cost_per_token": 1.5e-07,
            "output_cost_per_token": 6e-07,
            "cache_read_input_token_cost": 7.5e-08,
        }
    }))
    pr = Pricer.from_litellm(p)
    assert pr.version.startswith("litellm@")
    # 1000 input (no cache) + 100 output = 1000*0.15/1e6 + 100*0.60/1e6
    cost = pr.cost("gpt-4o-mini", Usage(input_tokens=1000, output_tokens=100))
    assert round(cost, 6) == round(1000 * 0.15 / 1e6 + 100 * 0.60 / 1e6, 6)


def test_litellm_and_yaml_agree_for_known_model(tmp_path):
    p = tmp_path / "ll.json"
    p.write_text(json.dumps({
        "gpt-4o-mini": {
            "input_cost_per_token": 1.5e-07,
            "output_cost_per_token": 6e-07,
            "cache_read_input_token_cost": 7.5e-08,
        }
    }))
    ll = Pricer.from_litellm(p)
    yaml_pricer = Pricer()
    u = Usage(input_tokens=2000, output_tokens=300, cache_read_tokens=500)
    assert round(ll.cost("gpt-4o-mini", u), 8) == round(yaml_pricer.cost("gpt-4o-mini", u), 8)


def test_yaml_fallback_still_works():
    pr = Pricer()  # bundled yaml
    assert pr.rate("gpt-4o-mini") is not None


def test_default_offline_falls_back_to_yaml(monkeypatch):
    # force both cache-miss and network failure -> yaml fallback, no raise
    import CostTrace.pricing as pricing

    def boom(url):
        raise OSError("no network")

    monkeypatch.setattr(pricing, "_load_litellm_json", boom)
    pr = Pricer.default(cache_path=None)
    assert pr.rate("gpt-4o-mini") is not None  # came from yaml
