import pytest
from typer.testing import CliRunner


class TestMetricsGroup:
    @pytest.fixture
    def runner(self):
        return CliRunner()

    @pytest.fixture
    def app(self):
        from rzr_aikit.cli import app as cli_app

        return cli_app

    def test_metrics_is_a_group_with_help(self, runner, app):
        result = runner.invoke(app, ["metrics", "--help"])
        assert result.exit_code == 0
        # групою стає — help показує секцію Commands
        assert "Commands" in result.stdout
        # a real subcommand is listed, not just the help-text phrase
        assert "serve" in result.stdout

    def test_root_help_still_lists_metrics(self, runner, app):
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "metrics" in result.stdout
