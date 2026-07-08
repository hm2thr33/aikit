from prometheus_client.parser import text_string_to_metric_families

FIXTURE_METRICS = """\
# TYPE vllm:time_to_first_token_seconds histogram
vllm:time_to_first_token_seconds_bucket{le="1.0",model_name="test-model"} 3
vllm:time_to_first_token_seconds_bucket{le="+Inf",model_name="test-model"} 4
vllm:time_to_first_token_seconds_count{model_name="test-model"} 4
vllm:time_to_first_token_seconds_sum{model_name="test-model"} 2.0
# TYPE vllm:time_per_output_token_seconds histogram
vllm:time_per_output_token_seconds_bucket{le="+Inf",model_name="test-model"} 100
vllm:time_per_output_token_seconds_count{model_name="test-model"} 100
vllm:time_per_output_token_seconds_sum{model_name="test-model"} 2.0
"""


class TestCollectModelStats:
    def test_collects_ttft_and_throughput(self):
        from rzr_aikit.metrics.stats import collect_model_stats

        families = list(text_string_to_metric_families(FIXTURE_METRICS))
        stats = collect_model_stats(families)

        assert stats["test-model"]["ttft_sum"] == 2.0
        assert stats["test-model"]["ttft_count"] == 4
        assert stats["test-model"]["trpt_count"] == 100

    def test_seeds_running_models_without_metrics(self):
        from rzr_aikit.metrics.stats import collect_model_stats

        stats = collect_model_stats([], model_ids=["idle-model"])
        assert "idle-model" in stats


E2E_MULTI_MODEL_METRICS = """\
# TYPE vllm:e2e_request_latency_seconds histogram
vllm:e2e_request_latency_seconds_bucket{le="1.0",model_name="model-a"} 2
vllm:e2e_request_latency_seconds_bucket{le="10.0",model_name="model-a"} 5
vllm:e2e_request_latency_seconds_bucket{le="+Inf",model_name="model-a"} 5
vllm:e2e_request_latency_seconds_count{model_name="model-a"} 5
vllm:e2e_request_latency_seconds_sum{model_name="model-a"} 12.0
vllm:e2e_request_latency_seconds_bucket{le="1.0",model_name="model-b"} 0
vllm:e2e_request_latency_seconds_bucket{le="+Inf",model_name="model-b"} 0
vllm:e2e_request_latency_seconds_count{model_name="model-b"} 0
vllm:e2e_request_latency_seconds_sum{model_name="model-b"} 0.0
"""


class TestE2eLatencyBoundAttribution:
    def test_flat_bucket_model_gets_no_borrowed_bound(self):
        """Regression: with two models in one e2e histogram family, a model with
        flat (all-equal) buckets must NOT be assigned a "bound" fabricated from
        another model's `le` label by the fallback branch.

        In reversed/filtered order model-b's buckets come first (samples[0] is
        model-b's +Inf bucket) and model-a trips the break. The original inline
        code keyed the fallback off the loop variable (the breaking sample,
        whose bound was just set), so no fallback write happened. Keying off
        samples[0] instead silently gives model-b a bound borrowed from
        model-a's le.
        """
        from rzr_aikit.metrics.stats import collect_model_stats

        families = list(text_string_to_metric_families(E2E_MULTI_MODEL_METRICS))
        stats = collect_model_stats(families)

        assert stats["model-a"]["bound"] == 10.0
        assert "bound" not in stats["model-b"]


class TestDeriveDisplayRows:
    def test_derives_human_readable_strings(self):
        from rzr_aikit.metrics.stats import collect_model_stats, derive_display_rows

        families = list(text_string_to_metric_families(FIXTURE_METRICS))
        rows = derive_display_rows(collect_model_stats(families), now=1000.0)

        assert len(rows) == 1
        model, uptime, ttft, single, parallel = rows[0]
        assert model == "test-model"
        assert uptime is None  # немає time_ts у фікстурі
        assert ttft == "500.00 ms"  # 2.0s / 4
        assert single == "50.00 tokens/sec"  # 100 / 2.0
        assert parallel is None  # немає gtt/bound
