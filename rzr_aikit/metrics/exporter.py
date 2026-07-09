import typer
from rich.console import Console

from rzr_aikit import metrics_app

console = Console()

GPU_LABELS = ["gpu", "name", "uuid"]

# metric suffix -> help text; full name = rzr_gpu_<suffix>
_GAUGES = {
    "temperature_celsius": "GPU core temperature in Celsius",
    "power_watts": "Current GPU power draw in Watts",
    "power_limit_watts": "Enforced GPU power limit in Watts",
    "fan_speed_percent": "GPU fan speed in percent",
    "clock_sm_hertz": "GPU SM clock in Hertz",
    "utilization_percent": "GPU utilization in percent",
    "memory_used_bytes": "GPU memory used in bytes",
    "memory_total_bytes": "GPU memory total in bytes",
}


def _read_gpu_samples() -> list[dict]:
    """
    Read one snapshot of per-GPU sensor values via NVML.

    Returns a list of dicts (one per GPU) with label keys ("gpu", "name",
    "uuid") and value keys matching _GAUGES suffixes. A key is absent when
    the sensor is unsupported on that device (e.g. fan on passive cards).
    """
    import pynvml

    samples = []
    for index in range(pynvml.nvmlDeviceGetCount()):
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            sample = {
                "gpu": str(index),
                "name": pynvml.nvmlDeviceGetName(handle),
                "uuid": pynvml.nvmlDeviceGetUUID(handle),
            }
        except pynvml.NVMLError:
            # device disappeared or is unqueryable — skip it, keep the rest
            continue
        readers = {
            "temperature_celsius": lambda h=handle: float(
                pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
            ),
            "power_watts": lambda h=handle: pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0,
            "power_limit_watts": lambda h=handle: pynvml.nvmlDeviceGetEnforcedPowerLimit(h) / 1000.0,
            "fan_speed_percent": lambda h=handle: float(pynvml.nvmlDeviceGetFanSpeed(h)),
            "clock_sm_hertz": lambda h=handle: pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM) * 1_000_000.0,
            "utilization_percent": lambda h=handle: float(pynvml.nvmlDeviceGetUtilizationRates(h).gpu),
        }
        for key, read in readers.items():
            try:
                sample[key] = read()
            except pynvml.NVMLError:
                # sensor unsupported on this device — skip this metric only
                continue
        try:
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            sample["memory_used_bytes"] = float(mem.used)
            sample["memory_total_bytes"] = float(mem.total)
        except pynvml.NVMLError:
            pass
        samples.append(sample)
    return samples


class GPUCollector:
    """prometheus-client custom collector exposing rzr_gpu_* gauges."""

    def collect(self):
        from prometheus_client.core import GaugeMetricFamily

        families = {
            key: GaugeMetricFamily(f"rzr_gpu_{key}", doc, labels=GPU_LABELS)
            for key, doc in _GAUGES.items()
        }
        for sample in _read_gpu_samples():
            labels = [sample["gpu"], sample["name"], sample["uuid"]]
            for key, family in families.items():
                if key in sample:
                    family.add_metric(labels, sample[key])
        yield from families.values()


@metrics_app.command()
def serve(
    port: int = typer.Option(
        9101, "--port", help="Port to expose Prometheus metrics on."
    ),
):
    """
    Serve GPU hardware metrics in Prometheus format.

    Exposes per-GPU temperature, power draw and limit, fan speed, SM clock,
    utilization and memory usage on /metrics for Prometheus scraping. Used by
    the AIKit Grafana cluster dashboards. Run one instance per node.

    Examples:

        $ rzr-aikit metrics serve
        $ rzr-aikit metrics serve --port 9101
    """
    import time

    import pynvml
    from prometheus_client import CollectorRegistry, start_http_server

    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError as e:
        console.print(
            f"NVML initialisation failed (no NVIDIA GPU or driver?): {e}",
            style="red",
        )
        raise typer.Exit(code=1)

    registry = CollectorRegistry()
    registry.register(GPUCollector())
    start_http_server(port, registry=registry)
    console.print(
        f"GPU metrics exporter listening on http://0.0.0.0:{port}/metrics",
        style="green",
    )

    import signal

    def _handle_sigterm(signum, frame):
        console.print("Received SIGTERM, shutting down GPU metrics exporter.")
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        raise typer.Exit()
