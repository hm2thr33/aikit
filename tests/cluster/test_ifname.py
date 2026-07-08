import pytest
from typer.testing import CliRunner


class TestClusterIfnameDefault:
    @pytest.fixture
    def runner(self):
        return CliRunner()

    @pytest.fixture
    def app(self):
        from rzr_aikit.cli import app as cli_app

        return cli_app

    def test_join_uses_autodetected_ifname(self, runner, app, mocker):
        mocker.patch(
            "rzr_aikit.utils.netif.get_default_ifname", return_value="enp1s0"
        )
        mocker.patch(
            "rzr_aikit.cluster.join.get_ip_from_ifname", return_value="192.168.1.5"
        )
        run_mock = mocker.patch("subprocess.run")

        result = runner.invoke(
            app, ["cluster", "join", "--address", "192.168.1.100:6379"]
        )

        assert result.exit_code == 0
        cmd = run_mock.call_args[0][0]
        assert cmd[0] == "start_ray_worker"
        ifname_index = cmd.index("--ifname")
        assert cmd[ifname_index + 1] == "enp1s0"
