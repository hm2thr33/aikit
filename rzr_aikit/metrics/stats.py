"""
Shared computation of model performance stats from vLLM Prometheus metrics.

Used by the `rzr-aikit metrics` CLI table and by `rzr-aikit metrics export`.
"""
import time
from collections import defaultdict


def collect_model_stats(metric_families, model_ids=()):
    """Accumulate raw per-model counters from parsed Prometheus metric families."""
    stats = defaultdict(dict)  # {model_name: {ttft_sum, ttft_count, ...}}
    for model_id in model_ids:
        stats[model_id]
    for metric in metric_families:
        if metric.name == "vllm:time_to_first_token_seconds":
            for ttft_sample in metric.samples:
                if ttft_sample.name == "vllm:time_to_first_token_seconds_count":
                    stats[ttft_sample.labels["model_name"]]["ttft_count"] = ttft_sample.value
                elif ttft_sample.name == "vllm:time_to_first_token_seconds_sum":
                    stats[ttft_sample.labels["model_name"]]["ttft_sum"] = ttft_sample.value
        elif metric.name == "vllm:request_success_created":
            # no dedicated metric for start time, use _created for it
            for time_sample in metric.samples:
                stats[time_sample.labels["model_name"]]["time_ts"] = time_sample.value
        elif metric.name == "vllm:time_per_output_token_seconds":
            for trpt_sample in metric.samples:
                if trpt_sample.name == "vllm:time_per_output_token_seconds_sum":
                    stats[trpt_sample.labels["model_name"]]["trpt_sum"] = trpt_sample.value
                elif trpt_sample.name == "vllm:time_per_output_token_seconds_count":
                    stats[trpt_sample.labels["model_name"]]["trpt_count"] = trpt_sample.value
        elif metric.name == "vllm:generation_tokens":
            sample = metric.samples[0]
            stats[sample.labels["model_name"]]["gtt"] = sample.value
        elif metric.name == "vllm:e2e_request_latency_seconds":
            samples = list(
                filter(
                    lambda s: s.name == "vllm:e2e_request_latency_seconds_bucket",
                    reversed(metric.samples),
                )
            )
            last = None
            for sam1, sam2 in zip(samples, samples[1:]):
                last = sam1
                if sam1.value > sam2.value:
                    stats[sam1.labels["model_name"]]["bound"] = float(sam1.labels["le"])
                    break
            if last is not None and "bound" not in stats[last.labels["model_name"]]:
                stats[last.labels["model_name"]]["bound"] = float(samples[-1].labels["le"])
    return stats


def derive_display_rows(stats, now=None):
    """Turn raw counters into display strings; None where data is missing."""
    now = time.time() if now is None else now
    rows = []
    for model_name, model_stat in stats.items():
        try:
            time_str = time.strftime("%H:%M:%S", time.gmtime(now - model_stat["time_ts"]))
        except KeyError:
            time_str = None
        try:
            ttft_avg = model_stat["ttft_sum"] / model_stat["ttft_count"]
            ttft_str = f"{ttft_avg * 1000:.2f} ms"
        except (KeyError, ZeroDivisionError):
            ttft_str = None
        try:
            token_per_sec = model_stat["trpt_count"] / model_stat["trpt_sum"]
            token_str = f"{token_per_sec:.2f} tokens/sec"
        except (KeyError, ZeroDivisionError):
            token_str = None
        try:
            token_per_sec_par = model_stat["gtt"] / model_stat["bound"]
            token_par_str = f"{token_per_sec_par:.2f} tokens/sec"
        except (KeyError, ZeroDivisionError):
            token_par_str = None
        rows.append((model_name, time_str, ttft_str, token_str, token_par_str))
    return rows
