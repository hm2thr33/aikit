import pytest
from typer.testing import CliRunner

FIXTURE_METRICS = """\
# TYPE vllm:time_to_first_token_seconds histogram
vllm:time_to_first_token_seconds_bucket{le="+Inf",model_name="test-model"} 4
vllm:time_to_first_token_seconds_count{model_name="test-model"} 4
vllm:time_to_first_token_seconds_sum{model_name="test-model"} 2.0
"""


class TestParseDuration:
    @pytest.mark.parametrize(
        "text,expected",
        [("5s", 5), ("30m", 1800), ("1h", 3600), ("2d", 172800)],
    )
    def test_valid(self, text, expected):
        from rzr_aikit.metrics.export import parse_duration

        assert parse_duration(text) == expected

    @pytest.mark.parametrize("text", ["", "5x", "h", "1.5h", "-5s"])
    def test_invalid_raises(self, text):
        from rzr_aikit.metrics.export import parse_duration

        with pytest.raises(ValueError):
            parse_duration(text)


class TestSnapshotExport:
    @pytest.fixture
    def runner(self):
        return CliRunner()

    @pytest.fixture
    def app(self):
        from rzr_aikit.cli import app as cli_app

        return cli_app

    def test_writes_raw_and_summary_sheets(self, runner, app, tmp_path, mocker):
        from openpyxl import load_workbook

        mocker.patch(
            "rzr_aikit.metrics.export.fetch_metrics_text",
            return_value=FIXTURE_METRICS,
        )
        output = tmp_path / "metrics.xlsx"

        result = runner.invoke(app, ["metrics", "export", "--output", str(output)])

        assert result.exit_code == 0, result.stdout
        workbook = load_workbook(output)
        assert set(workbook.sheetnames) == {"Raw", "Summary"}

        raw_rows = list(workbook["Raw"].values)
        assert raw_rows[0] == ("metric", "labels", "value", "type")
        assert any("vllm:time_to_first_token_seconds_sum" in r[0] for r in raw_rows[1:])

        summary_rows = list(workbook["Summary"].values)
        assert summary_rows[0][0] == "Model"
        assert summary_rows[1][0] == "test-model"
        assert summary_rows[1][2] == "500.00 ms"

    def test_unreachable_endpoint_exits_nonzero(self, runner, app, tmp_path, mocker):
        from urllib.error import URLError

        mocker.patch(
            "rzr_aikit.metrics.export.fetch_metrics_text",
            side_effect=URLError("refused"),
        )
        result = runner.invoke(
            app, ["metrics", "export", "--output", str(tmp_path / "m.xlsx")]
        )
        assert result.exit_code == 1
        assert "Is a model running" in result.stdout


class TestRangeExportErrors:
    @pytest.fixture
    def runner(self):
        return CliRunner()

    @pytest.fixture
    def app(self):
        from rzr_aikit.cli import app as cli_app

        return cli_app

    def test_unreachable_prometheus_exits_nonzero(self, runner, app, tmp_path, mocker):
        from urllib.error import URLError

        mocker.patch(
            "rzr_aikit.metrics.export_range.query_range",
            side_effect=URLError("refused"),
        )
        result = runner.invoke(
            app,
            [
                "metrics",
                "export",
                "--output",
                str(tmp_path / "r.xlsx"),
                "--prometheus",
                "http://localhost:9",
            ],
        )
        assert result.exit_code == 1
        assert "Prometheus" in result.stdout
        assert not isinstance(result.exception, URLError)
