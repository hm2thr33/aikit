class TestRayLifecycle:
    def test_teardown_without_marker_is_noop(self, tmp_path, mocker):
        from rzr_aikit.utils import ray_lifecycle

        mocker.patch.object(
            ray_lifecycle, "MARKER_PATH", str(tmp_path / "marker")
        )
        run_mock = mocker.patch("subprocess.run")

        assert ray_lifecycle.teardown_ray_if_owned() is False
        run_mock.assert_not_called()

    def test_teardown_with_marker_stops_ray_and_removes_marker(self, tmp_path, mocker):
        import os

        from rzr_aikit.utils import ray_lifecycle

        marker = tmp_path / "marker"
        mocker.patch.object(ray_lifecycle, "MARKER_PATH", str(marker))
        run_mock = mocker.patch("subprocess.run")

        ray_lifecycle.mark_ray_owned()
        assert marker.exists()

        assert ray_lifecycle.teardown_ray_if_owned() is True
        run_mock.assert_called_once_with(["ray", "stop"], check=False)
        assert not os.path.exists(str(marker))

    def test_raylet_running_detects_process(self, mocker):
        from rzr_aikit.utils import ray_lifecycle

        proc = mocker.MagicMock()
        proc.info = {
            "name": "raylet",
            "cmdline": ["/usr/bin/raylet"],
            "status": "sleeping",
        }
        mocker.patch("psutil.process_iter", return_value=[proc])
        assert ray_lifecycle.raylet_running() is True

    def test_raylet_running_false_when_absent(self, mocker):
        from rzr_aikit.utils import ray_lifecycle

        mocker.patch("psutil.process_iter", return_value=[])
        assert ray_lifecycle.raylet_running() is False

    def test_raylet_running_ignores_zombies(self, mocker):
        import psutil

        from rzr_aikit.utils import ray_lifecycle

        proc = mocker.MagicMock()
        proc.info = {
            "name": "raylet",
            "cmdline": [],
            "status": psutil.STATUS_ZOMBIE,
        }
        mocker.patch("psutil.process_iter", return_value=[proc])
        assert ray_lifecycle.raylet_running() is False
