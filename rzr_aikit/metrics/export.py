import json
import re

import typer
from rich.console import Console

from rzr_aikit import metrics_app

console = Console()

DEFAULT_VLLM_URL = "http://localhost:8000/metrics"

_DURATION_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400}


def parse_duration(text: str) -> int:
    """Parse a duration like '30m', '1h', '5s' into seconds."""
    match = re.fullmatch(r"(\d+)([smhd])", text.strip())
    if not match:
        raise ValueError(
            f"Invalid duration {text!r}. Use <number><unit>, e.g. 30s, 15m, 1h, 2d."
        )
    return int(match.group(1)) * _DURATION_UNITS[match.group(2)]


def fetch_metrics_text(url: str) -> str:
    """Fetch the raw Prometheus text exposition from a /metrics endpoint."""
    import urllib.request

    with urllib.request.urlopen(url, timeout=10) as response:
        return response.read().decode("utf-8")


def write_snapshot_workbook(metrics_text: str, output: str) -> None:
    """Write a point-in-time /metrics snapshot into an xlsx workbook."""
    from openpyxl import Workbook
    from prometheus_client.parser import text_string_to_metric_families

    from rzr_aikit.metrics.stats import collect_model_stats, derive_display_rows

    families = list(text_string_to_metric_families(metrics_text))

    workbook = Workbook()
    raw = workbook.active
    raw.title = "Raw"
    raw.append(["metric", "labels", "value", "type"])
    for family in families:
        for sample in family.samples:
            raw.append(
                [
                    sample.name,
                    json.dumps(sample.labels, sort_keys=True),
                    sample.value,
                    family.type,
                ]
            )

    summary = workbook.create_sheet("Summary")
    summary.append(
        ["Model", "Uptime", "TTFT", "Output Throughput (single)", "Output Throughput (parallel)"]
    )
    for row in derive_display_rows(collect_model_stats(families)):
        summary.append(list(row))

    workbook.save(output)


@metrics_app.command()
def export(
    output: str = typer.Option(
        "metrics.xlsx", "--output", "-o", help="Path of the .xlsx file to write."
    ),
    url: str = typer.Option(
        DEFAULT_VLLM_URL, "--url", help="vLLM /metrics endpoint for snapshot mode."
    ),
    prometheus: str | None = typer.Option(
        None,
        "--prometheus",
        help="Prometheus base URL (e.g. http://localhost:9090). Switches to time-range mode.",
    ),
    last: str = typer.Option(
        "1h", "--last", help="Time window for range mode, e.g. 30m, 1h, 2d."
    ),
    step: str = typer.Option(
        "5s", "--step", help="Sampling step for range mode, e.g. 5s, 1m."
    ),
):
    """
    Export model and hardware metrics to an Excel workbook.

    Snapshot mode (default) captures the current vLLM /metrics output into
    'Raw' and 'Summary' sheets. Range mode (--prometheus) queries Prometheus
    for a time window and writes one sheet per metric with the full series.

    Examples:

        $ rzr-aikit metrics export -o snapshot.xlsx
        $ rzr-aikit metrics export -o run.xlsx --prometheus http://localhost:9090 --last 1h --step 5s
    """
    from urllib.error import URLError

    try:
        if prometheus:
            from rzr_aikit.metrics.export_range import write_range_workbook

            try:
                write_range_workbook(
                    prometheus, parse_duration(last), parse_duration(step), output
                )
            except (URLError, OSError) as e:
                console.print(
                    f"Cannot reach Prometheus at {prometheus}: {e}",
                    style="red",
                )
                raise typer.Exit(code=1)
        else:
            try:
                metrics_text = fetch_metrics_text(url)
            except (URLError, OSError) as e:
                console.print(
                    f"Cannot reach vLLM metrics endpoint {url}: {e}. Is a model running?",
                    style="red",
                )
                raise typer.Exit(code=1)
            write_snapshot_workbook(metrics_text, output)
    except ValueError as e:
        console.print(str(e), style="red")
        raise typer.Exit(code=1)
    console.print(f"Metrics exported to {output}", style="green")
