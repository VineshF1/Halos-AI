"""Tests for tracing and metrics rendering."""

from observability import METRICS, Metrics, Trace, start_trace


def test_metrics_counter_and_histogram_render():
    m = Metrics()
    m.inc("halos_test_total", {"route": "/x"})
    m.inc("halos_test_total", {"route": "/x"})
    m.observe("halos_latency_seconds", 0.3)
    text = m.render()
    assert 'halos_test_total{route="/x"} 2' in text
    assert "# TYPE halos_latency_seconds histogram" in text
    assert "halos_latency_seconds_count 1" in text
    assert 'le="+Inf"} 1' in text


def test_trace_accounting_and_cost():
    trace = Trace(route="/test")
    trace.add_tokens("prompt", 1000)
    trace.add_tokens("completion", 500)
    trace.add_tokens("embed", 200)
    trace.add_stage("retrieve", 12.5)
    trace.add_stage("retrieve", 7.5)
    trace.total_ms = 100.0
    payload = trace.as_dict()
    assert payload["prompt_tokens"] == 1000
    assert payload["completion_tokens"] == 500
    assert payload["embed_tokens"] == 200
    assert payload["stages_ms"]["retrieve"] == 20.0
    assert payload["cost_usd"] >= 0.0


def test_start_trace_sets_current():
    from observability import current_trace
    trace = start_trace("/unit")
    assert current_trace() is trace
    assert METRICS.render().count("halos_") >= 0
