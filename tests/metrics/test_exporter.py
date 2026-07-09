import sys


class FakeNVMLError(Exception):
    pass


class TestReadGpuSamples:
    def test_skips_gpu_with_enumeration_error(self, mocker):
        from rzr_aikit.metrics import exporter

        fake = mocker.MagicMock()
        fake.NVMLError = FakeNVMLError
        fake.NVML_TEMPERATURE_GPU = 0
        fake.NVML_CLOCK_SM = 1
        fake.nvmlDeviceGetCount.return_value = 2

        def get_handle(index):
            if index == 0:
                raise FakeNVMLError("no such device")
            return f"handle-{index}"

        fake.nvmlDeviceGetHandleByIndex.side_effect = get_handle
        fake.nvmlDeviceGetName.return_value = "NVIDIA GeForce RTX 3090"
        fake.nvmlDeviceGetUUID.return_value = "GPU-bbbb"
        fake.nvmlDeviceGetTemperature.return_value = 70
        fake.nvmlDeviceGetPowerUsage.return_value = 250000
        fake.nvmlDeviceGetEnforcedPowerLimit.return_value = 350000
        fake.nvmlDeviceGetFanSpeed.return_value = 40
        fake.nvmlDeviceGetClockInfo.return_value = 1500
        fake.nvmlDeviceGetUtilizationRates.return_value = mocker.MagicMock(gpu=55)
        mem = mocker.MagicMock()
        mem.used = 1024
        mem.total = 2048
        fake.nvmlDeviceGetMemoryInfo.return_value = mem

        mocker.patch.dict(sys.modules, {"pynvml": fake})

        samples = exporter._read_gpu_samples()

        assert len(samples) == 1
        assert samples[0]["gpu"] == "1"


class TestGPUCollector:
    def test_collector_yields_gauges_with_labels(self, mocker):
        from rzr_aikit.metrics import exporter

        mocker.patch.object(
            exporter,
            "_read_gpu_samples",
            return_value=[
                {
                    "gpu": "0",
                    "name": "NVIDIA GeForce RTX 3090",
                    "uuid": "GPU-aaaa",
                    "temperature_celsius": 67.0,
                    "power_watts": 285.5,
                    "memory_used_bytes": 1024.0,
                    "memory_total_bytes": 2048.0,
                },
                {
                    "gpu": "1",
                    "name": "NVIDIA GeForce RTX 3090",
                    "uuid": "GPU-bbbb",
                    "temperature_celsius": 71.0,
                },
            ],
        )

        families = {f.name: f for f in exporter.GPUCollector().collect()}

        temp = families["rzr_gpu_temperature_celsius"]
        assert len(temp.samples) == 2
        assert temp.samples[0].value == 67.0
        assert temp.samples[0].labels == {
            "gpu": "0",
            "name": "NVIDIA GeForce RTX 3090",
            "uuid": "GPU-aaaa",
        }

        # sensor missing from GPU 1's sample does not create a series for it
        power = families["rzr_gpu_power_watts"]
        assert len(power.samples) == 1

        # sensor missing everywhere — family has no series, but is present
        assert families["rzr_gpu_fan_speed_percent"].samples == []

    def test_all_expected_families_exposed(self, mocker):
        from rzr_aikit.metrics import exporter

        mocker.patch.object(exporter, "_read_gpu_samples", return_value=[])
        names = {f.name for f in exporter.GPUCollector().collect()}
        assert names == {
            "rzr_gpu_temperature_celsius",
            "rzr_gpu_power_watts",
            "rzr_gpu_power_limit_watts",
            "rzr_gpu_fan_speed_percent",
            "rzr_gpu_clock_sm_hertz",
            "rzr_gpu_utilization_percent",
            "rzr_gpu_memory_used_bytes",
            "rzr_gpu_memory_total_bytes",
        }
