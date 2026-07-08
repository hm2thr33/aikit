#!/usr/bin/env python3
import typer
from typing_extensions import Annotated
from rich.console import Console
from rich.panel import Panel
from rich.bar import Bar

from rzr_aikit import metrics_app
from rzr_aikit.utils.spinner import spinner

console = Console()


@metrics_app.callback(invoke_without_command=True)
def metrics(
    ctx: typer.Context,
    help: Annotated[
        bool,
        typer.Option(
            "--help",
            help="Display help information including usage syntax, available options, and examples.",
        ),
    ] = False,
):
    """
    Retrieve model and hardware metrics.

    This command displays comprehensive performance metrics for running models,
    including time to first token (TTFT), output throughput for single and parallel
    requests, uptime, and GPU resource utilization. Metrics are collected from the
    vLLM server's Prometheus endpoints.

    """
    if help:
        typer.echo(ctx.get_help())
        raise typer.Exit()
    if ctx.invoked_subcommand is not None:
        return
    _show_metrics()


@spinner("Retrieving model performance and resource utilization...", console=console)
def _show_metrics():
    from rzr_aikit.utils.mlib import get_cuda_gpu_infos, get_metrics, get_running_models
    from rzr_aikit.metrics.stats import collect_model_stats, derive_display_rows
    from accelerate.utils import convert_bytes
    from rich.table import Table

    stats = collect_model_stats(
        get_metrics(), model_ids=(model.id for model in get_running_models())
    )

    table = Table(show_header=True, header_style="bold", box=None)
    table.add_column("Model Name", no_wrap=True)
    table.add_column("Uptime")
    table.add_column("TTFT")
    table.add_column("Output Throughput (single)")
    table.add_column("Output Throughput (parallel)")
    table.add_row("", "", "", "", "")  # blank row for spacing
    for row in derive_display_rows(stats):
        table.add_row(*row)

    perf_panel = Panel(
        table,
        title=f"Model Performance Summary",
        title_align="left",
        border_style="green",
        expand=False,
    )

    from psutil import virtual_memory

    ram_metric = virtual_memory()
    usage = (ram_metric.total - ram_metric.available) / ram_metric.total
    bar = Bar(size=1, begin=0, end=usage, width=20, bgcolor="bright_black")

    resource_table = Table(show_header=True, header_style="bold", box=None)
    resource_table.add_column("Name")
    resource_table.add_column("Usage")
    # blank row for spacing
    resource_table.add_row("", "", "", "", "")
    resource_table.add_row(
        "System RAM",
        f"{convert_bytes(ram_metric.total - ram_metric.available)}/{convert_bytes(ram_metric.total)}",
        bar,
        f"{ram_metric.percent}%",
    )

    gpu_infos = get_cuda_gpu_infos()
    for info in gpu_infos:
        mem = info["mem"]
        usage = mem.used / mem.total
        bar = Bar(size=1, begin=0, end=usage, width=20, bgcolor="bright_black")

        resource_table.add_row(
            info["name"],
            f"{convert_bytes(mem.used)}/{convert_bytes(mem.total)}",
            bar,
            f"{mem.used / mem.total * 100:.2f}%",
        )
    ram_panel = Panel(
        resource_table,
        title=f"Resource Utilization",
        title_align="left",
        border_style="green",
        expand=False,
    )

    console.print(perf_panel)
    console.print(ram_panel)
