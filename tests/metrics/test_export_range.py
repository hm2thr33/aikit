class TestWriteRangeWorkbook:
    def test_one_sheet_per_metric_with_series_columns(self, tmp_path, mocker):
        from datetime import datetime, timezone

        from openpyxl import load_workbook

        from rzr_aikit.metrics import export_range

        fake_series = [
            {
                "metric": {"model_name": "test-model", "__name__": "vllm:generation_tokens_total"},
                "values": [[100.0, "5"], [105.0, "6"]],
            },
            {"metric": {"model_name": "other"}, "values": [[100.0, "1"]]},
        ]
        mocker.patch.object(export_range, "query_range", return_value=fake_series)
        output = tmp_path / "range.xlsx"

        export_range.write_range_workbook(
            "http://prom:9090", last_seconds=60, step_seconds=5,
            output=str(output), now=200.0,
        )

        workbook = load_workbook(output)
        assert set(workbook.sheetnames) == set(export_range.RANGE_QUERIES)

        sheet = workbook[list(export_range.RANGE_QUERIES)[0]]
        rows = list(sheet.values)
        assert rows[0][0] == "timestamp"
        assert '"model_name": "test-model"' in rows[0][1]
        assert "__name__" not in rows[0][1]

        expected_100 = datetime.fromtimestamp(100.0, tz=timezone.utc).isoformat()
        expected_105 = datetime.fromtimestamp(105.0, tz=timezone.utc).isoformat()
        assert rows[1] == (expected_100, 5.0, 1.0)
        assert rows[2] == (expected_105, 6.0, None)

    def test_empty_series_writes_no_data_marker(self, tmp_path, mocker):
        from openpyxl import load_workbook

        from rzr_aikit.metrics import export_range

        mocker.patch.object(export_range, "query_range", return_value=[])
        output = tmp_path / "range.xlsx"

        export_range.write_range_workbook(
            "http://prom:9090", 60, 5, str(output), now=200.0
        )

        workbook = load_workbook(output)
        first = workbook[list(export_range.RANGE_QUERIES)[0]]
        assert list(first.values)[0] == ("no data",)
