class TestStartServer:
    """Tests for rzr_aikit.model.run.start_server's failure diagnostics."""

    def test_start_server_reports_log_tail_on_silent_failure(self, mocker, capsys):
        from rzr_aikit.model import run

        engine = mocker.MagicMock()
        process = mocker.MagicMock()
        process.poll.return_value = 1
        engine.serve.return_value = process
        engine.omni = False

        mocker.patch(
            "builtins.open",
            mocker.mock_open(
                read_data=(
                    "usage: vllm serve\n"
                    "vllm serve: error: unrecognized arguments: --enable-auto-tool-choicee\n"
                )
            ),
        )

        run.start_server(engine)

        captured = capsys.readouterr()
        assert "unrecognized arguments" in captured.out
        assert captured.out.strip() != "Error starting server: None"

    def test_start_server_survives_rich_markup_hostile_log_lines(self, mocker, capsys):
        from rzr_aikit.model import run

        engine = mocker.MagicMock()
        process = mocker.MagicMock()
        process.poll.return_value = 1
        engine.serve.return_value = process
        engine.omni = False

        mocker.patch(
            "builtins.open",
            mocker.mock_open(
                read_data=(
                    "[rank0]: init failed\n"
                    "[/broken]\n"
                )
            ),
        )

        # Must not raise (rich.errors.MarkupError) and must not swallow
        # bracketed fragments as markup tags.
        result = run.start_server(engine)

        assert result is None
        captured = capsys.readouterr()
        assert "[rank0]: init failed" in captured.out

    def test_start_server_keeps_explicit_error_line(self, mocker, capsys):
        from rzr_aikit.model import run

        engine = mocker.MagicMock()
        process = mocker.MagicMock()
        process.poll.return_value = 1
        engine.serve.return_value = process
        engine.omni = False

        mocker.patch(
            "builtins.open",
            mocker.mock_open(read_data="Error: something bad\n"),
        )

        run.start_server(engine)

        captured = capsys.readouterr()
        assert "Error: something bad" in captured.out
