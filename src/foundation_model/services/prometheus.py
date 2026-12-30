"""The server's metrics in the Prometheus text format (version 0.0.4), for ``GET /metrics``.

Everything comes from the same figures as ``GET /api/v1/server/metrics``: nothing is measured here,
and a figure the server does not have (``None``) is left out rather than written as 0.  The latency
quantiles are those of the latest answers (:class:`~foundation_model.services.monitor.LatencyStats`),
so they are gauges, not a Prometheus summary.
"""

from __future__ import annotations

import math
from typing import Any

__all__ = ["CONTENT_TYPE", "escape_label", "render"]

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


def escape_label(value: Any) -> str:
    return str(value).replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\\n")


def _number(value: Any) -> str | None:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "+Inf" if value > 0 else "-Inf"
        return repr(value)
    return None


class _Writer:
    """Samples grouped by metric, each group once with its HELP and TYPE, as the format requires."""

    def __init__(self) -> None:
        self._families: dict[str, list[str]] = {}

    def sample(self, name: str, kind: str, help_text: str, value: Any, labels: dict[str, Any] | None = None) -> None:
        text = _number(value)
        if text is None:
            return  # not known here: left out, never written as 0
        family = self._families.setdefault(name, [f"# HELP {name} {help_text}", f"# TYPE {name} {kind}"])
        label_text = ",".join(f'{key}="{escape_label(val)}"' for key, val in (labels or {}).items())
        family.append(f"{name}{{{label_text}}} {text}" if label_text else f"{name} {text}")

    @property
    def lines(self) -> list[str]:
        return [line for family in self._families.values() for line in family]


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def render(metrics: dict[str, Any], *, counters: dict[str, float] | None = None) -> str:
    """``metrics`` as the JSON metrics endpoint gives them; ``counters`` the server's totals."""
    out = _Writer()
    server, cpu, memory = _dict(metrics.get("server")), _dict(metrics.get("cpu")), _dict(metrics.get("memory"))
    swap, process, model = _dict(metrics.get("swap")), _dict(metrics.get("process")), _dict(server.get("model"))
    counters = counters or {}
    out.sample("asble_up", "gauge", "1 when the Asble server answered this scrape.", 1)
    out.sample("asble_uptime_seconds", "gauge", "Seconds since the server started.", server.get("uptime_seconds"))
    out.sample("asble_requests_total", "counter", "Generation requests since the start.", server.get("requests"))
    out.sample("asble_request_errors_total", "counter", "Generation requests that ended in an error.",
               server.get("errors"))
    out.sample("asble_external_requests_total", "counter", "Requests sent to an external provider.",
               server.get("external_requests"))
    if isinstance(server.get("providers_down"), list):
        out.sample("asble_providers_passed_over", "gauge",
                   "External providers passed over now because their latest requests found them down.",
                   len(server["providers_down"]))
    for code, count in sorted(_dict(server.get("error_responses")).items()):
        out.sample("asble_error_responses_total", "counter",
                   "Answers with an error status, by status code (health and readiness probes not counted).",
                   count, {"code": code})
    for key, name, help_text in (
            ("prompt_tokens", "asble_prompt_tokens_total", "Prompt tokens read by models on this server."),
            ("completion_tokens", "asble_completion_tokens_total", "Tokens written by models on this server."),
            ("reading_seconds", "asble_reading_seconds_total", "Seconds spent reading prompts."),
            ("writing_seconds", "asble_writing_seconds_total", "Seconds spent writing answers.")):
        out.sample(name, "counter", help_text, counters.get(key))
    out.sample("asble_model_loaded", "gauge", "1 when a model is loaded.", bool(model.get("loaded")))
    if model.get("model"):
        out.sample("asble_model_info", "gauge", "The loaded model (always 1).", 1,
                   {"model": model.get("model"), "precision": model.get("precision") or "",
                    "adapter": "true" if model.get("adapter") else "false"})
    last = _dict(model.get("last_load"))
    if last.get("model"):
        out.sample("asble_model_last_load_seconds", "gauge", "How long the last model load took.", last.get("seconds"),
                   {"model": last.get("model")})
    out.sample("asble_model_busy", "gauge", "1 while a request is using the model.", model.get("busy"))
    out.sample("asble_queue_waiting", "gauge", "Requests waiting for the model now.", model.get("waiting"))
    out.sample("asble_queue_peak_waiting", "gauge", "The most requests that waited at once since the start.",
               model.get("peak_waiting"))
    out.sample("asble_queue_limit", "gauge", "Waiting requests beyond which a request is refused as busy.",
               model.get("max_waiting"))
    out.sample("asble_requests_served_total", "counter", "Requests the model has answered.",
               model.get("requests_served"))
    for row in server.get("latency") or []:
        row = _dict(row)
        labels = {"profile": row.get("profile"), "model": row.get("model")}
        out.sample("asble_latency_answers", "gauge", "Answers the latency quantiles are taken over.", row.get("answers"),
                   labels)
        for quantile, field in (("0.5", "median"), ("0.9", "p90")):
            out.sample("asble_answer_seconds", "gauge",
                       "Seconds from a request's arrival to the end of its answer, over the latest answers.",
                       _dict(row.get("total_seconds")).get(field), {**labels, "quantile": quantile})
        first = _dict(row.get("first_token_seconds"))
        for quantile, field in (("0.5", "median"), ("0.9", "p90")):
            out.sample("asble_first_token_seconds", "gauge",
                       "Seconds from a request's arrival to its first token, over the latest answers.",
                       first.get(field), {**labels, "quantile": quantile})
    out.sample("asble_cpu_percent", "gauge", "CPU use of the whole machine, in percent.", cpu.get("percent"))
    out.sample("asble_cpu_cores", "gauge", "CPU cores.", cpu.get("cores"))
    out.sample("asble_memory_total_bytes", "gauge", "Memory of the machine.", memory.get("total_bytes"))
    out.sample("asble_memory_available_bytes", "gauge", "Memory free for new programs.", memory.get("available_bytes"))
    out.sample("asble_swap_total_bytes", "gauge", "Swap space.", swap.get("total_bytes"))
    out.sample("asble_swap_free_bytes", "gauge", "Free swap space.", swap.get("free_bytes"))
    out.sample("asble_process_resident_bytes", "gauge", "Memory the server process uses.", process.get("rss_bytes"))
    out.sample("asble_process_peak_resident_bytes", "gauge", "The most memory the server process has used.",
               process.get("peak_rss_bytes"))
    return "\n".join(out.lines) + "\n"
