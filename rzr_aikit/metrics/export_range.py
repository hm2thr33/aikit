"""Time-range export of AIKit metrics from the Prometheus HTTP API to xlsx."""
import json

# sheet name (<=31 chars, Excel limit) -> PromQL query
RANGE_QUERIES = {
    "throughput_tok_s": 'sum by(model_name) (rate(vllm:generation_tokens_total[1m]))',
    "ttft_p50_s": 'histogram_quantile(0.5, sum by(le) (rate(vllm:time_to_first_token_seconds_bucket[1m])))',
    "itl_p50_s": 'histogram_quantile(0.5, sum by(le) (rate(vllm:time_per_output_token_seconds_bucket[1m])))',
    "requests_per_s": 'sum by(node, finished_reason) (rate(vllm:request_success_total[1m]))',
    "requests_running": 'sum by(model_name, node) (vllm:num_requests_running)',
    "gram_used_mb": 'ray_node_gram_used',
    "gpu_util_ray_pct": 'ray_node_gpus_utilization',
    "gpu_temp_c": 'rzr_gpu_temperature_celsius',
    "gpu_power_w": 'rzr_gpu_power_watts',
    "gpu_util_pct": 'rzr_gpu_utilization_percent',
}


def query_range(prometheus_url: str, query: str, start: float, end: float, step: int) -> list[dict]:
    """Run a Prometheus range query, return the raw result list."""
    import urllib.parse
    import urllib.request

    params = urllib.parse.urlencode(
        {"query": query, "start": start, "end": end, "step": step}
    )
    url = f"{prometheus_url.rstrip('/')}/api/v1/query_range?{params}"
    with urllib.request.urlopen(url, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if payload.get("status") != "success":
        raise ValueError(f"Prometheus query failed: {payload}")
    return payload["data"]["result"]


def write_range_workbook(
    prometheus_url: str,
    last_seconds: int,
    step_seconds: int,
    output: str,
    now: float | None = None,
) -> None:
    """Write one sheet per RANGE_QUERIES metric; rows = timestamps, cols = series."""
    import time as time_module
    from datetime import datetime, timezone

    from openpyxl import Workbook

    end = time_module.time() if now is None else now
    start = end - last_seconds

    workbook = Workbook()
    workbook.remove(workbook.active)
    for sheet_name, query in RANGE_QUERIES.items():
        series = query_range(prometheus_url, query, start, end, step_seconds)
        sheet = workbook.create_sheet(sheet_name[:31])
        if not series:
            sheet.append(["no data"])
            continue
        sheet.append(
            ["timestamp"]
            + [
                json.dumps(
                    {k: v for k, v in s["metric"].items() if k != "__name__"},
                    sort_keys=True,
                )
                for s in series
            ]
        )
        timestamps = sorted({ts for s in series for ts, _ in s["values"]})
        value_maps = [{ts: value for ts, value in s["values"]} for s in series]
        for ts in timestamps:
            sheet.append(
                [datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()]
                + [
                    float(value_map[ts]) if ts in value_map else None
                    for value_map in value_maps
                ]
            )
    workbook.save(output)
