ROUTE_FIXTURE = """\
Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\t\tMTU\tWindow\tIRTT
enp1s0\t00000000\t0101A8C0\t0003\t0\t0\t100\t00000000\t0\t0\t0
enp1s0\t0001A8C0\t00000000\t0001\t0\t0\t100\t00FFFFFF\t0\t0\t0
"""

ROUTE_NO_DEFAULT = """\
Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\t\tMTU\tWindow\tIRTT
enp1s0\t0001A8C0\t00000000\t0001\t0\t0\t100\t00FFFFFF\t0\t0\t0
"""


class TestGetDefaultIfname:
    def test_finds_default_route_interface(self, tmp_path):
        from rzr_aikit.utils.netif import get_default_ifname

        route = tmp_path / "route"
        route.write_text(ROUTE_FIXTURE)
        assert get_default_ifname(route_path=str(route)) == "enp1s0"

    def test_no_default_route_returns_none(self, tmp_path):
        from rzr_aikit.utils.netif import get_default_ifname

        route = tmp_path / "route"
        route.write_text(ROUTE_NO_DEFAULT)
        assert get_default_ifname(route_path=str(route)) is None

    def test_missing_file_returns_none(self):
        from rzr_aikit.utils.netif import get_default_ifname

        assert get_default_ifname(route_path="/nonexistent/route") is None


class TestResolveIfname:
    def test_explicit_ifname_passes_through(self, mocker):
        from rzr_aikit.utils import netif

        detect = mocker.patch.object(netif, "get_default_ifname")
        assert netif.resolve_ifname("enp130s0") == "enp130s0"
        detect.assert_not_called()

    def test_none_autodetects(self, mocker):
        from rzr_aikit.utils import netif

        mocker.patch.object(netif, "get_default_ifname", return_value="enp1s0")
        assert netif.resolve_ifname(None) == "enp1s0"

    def test_none_falls_back_to_eth0(self, mocker):
        from rzr_aikit.utils import netif

        mocker.patch.object(netif, "get_default_ifname", return_value=None)
        assert netif.resolve_ifname(None) == "eth0"
