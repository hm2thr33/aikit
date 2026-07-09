import pytest
import psutil


class TestStopProcess:
    """Tests for rzr_aikit.model.stop.stop_process."""

    def test_stop_process_terminates_children_too(self, mocker):
        from rzr_aikit.model import stop

        parent = mocker.MagicMock()
        parent.pid = 100
        child1 = mocker.MagicMock()
        child1.pid = 101
        child2 = mocker.MagicMock()
        child2.pid = 102
        parent.children.return_value = [child1, child2]

        wait_procs_mock = mocker.patch(
            "rzr_aikit.model.stop.psutil.wait_procs",
            return_value=([parent, child1, child2], []),
        )

        stop.stop_process(parent)

        parent.children.assert_called_once_with(recursive=True)
        parent.terminate.assert_called_once()
        child1.terminate.assert_called_once()
        child2.terminate.assert_called_once()
        wait_procs_mock.assert_called_once()
        # All three procs must be part of the tracked tree.
        waited_procs = wait_procs_mock.call_args[0][0]
        assert set(waited_procs) == {parent, child1, child2}

    def test_stop_process_force_kills_survivors(self, mocker, capsys):
        from rzr_aikit.model import stop

        parent = mocker.MagicMock()
        parent.pid = 200
        child = mocker.MagicMock()
        child.pid = 201
        parent.children.return_value = [child]

        mocker.patch(
            "rzr_aikit.model.stop.psutil.wait_procs",
            side_effect=[
                ([], [parent, child]),
                ([parent, child], []),
            ],
        )

        stop.stop_process(parent)

        parent.kill.assert_called_once()
        child.kill.assert_called_once()

        captured = capsys.readouterr()
        assert "stopped successfully" in captured.out
        assert "Forcing kill" in captured.out
        assert "[200, 201]" in captured.out

    def test_stop_process_gives_up_on_zombies(self, mocker, capsys):
        from rzr_aikit.model import stop

        parent = mocker.MagicMock()
        parent.pid = 300
        parent.children.return_value = []

        mocker.patch(
            "rzr_aikit.model.stop.psutil.wait_procs",
            side_effect=[
                ([], [parent]),
                ([], [parent]),
            ],
        )

        # Should return normally, not hang.
        stop.stop_process(parent)

        captured = capsys.readouterr()
        normalized = " ".join(captured.out.split())
        assert "not waiting further" in normalized
        assert "[300]" in normalized

    def test_stop_process_handles_parent_dying_before_children_lookup(self, mocker):
        from rzr_aikit.model import stop

        parent = mocker.MagicMock()
        parent.pid = 400
        parent.children.side_effect = psutil.NoSuchProcess(400)

        wait_procs_mock = mocker.patch(
            "rzr_aikit.model.stop.psutil.wait_procs",
            return_value=([parent], []),
        )

        # Must not raise: proceed with just the parent.
        stop.stop_process(parent)

        parent.terminate.assert_called_once()
        waited_procs = wait_procs_mock.call_args[0][0]
        assert waited_procs == [parent]

    def test_stop_process_continues_after_access_denied(self, mocker):
        from rzr_aikit.model import stop

        parent = mocker.MagicMock()
        parent.pid = 500
        child1 = mocker.MagicMock()
        child1.pid = 501
        child1.terminate.side_effect = psutil.AccessDenied(501)
        child1.kill.side_effect = psutil.AccessDenied(501)
        child2 = mocker.MagicMock()
        child2.pid = 502
        parent.children.return_value = [child1, child2]

        mocker.patch(
            "rzr_aikit.model.stop.psutil.wait_procs",
            side_effect=[
                ([parent], [child1, child2]),
                ([child1, child2], []),
            ],
        )

        stop.stop_process(parent)

        # AccessDenied on child1 must not abort the loop: child2 still gets
        # terminated, and both survivors still get the kill attempt.
        parent.terminate.assert_called_once()
        child1.terminate.assert_called_once()
        child2.terminate.assert_called_once()
        child1.kill.assert_called_once()
        child2.kill.assert_called_once()


class TestStopCommand:
    """Tests for rzr_aikit.model.stop.stop's Ray-teardown-on-interrupt behavior."""

    def test_stop_runs_ray_teardown_on_interrupt(self, mocker):
        from rzr_aikit.model import stop

        mocker.patch(
            "rzr_aikit.model.stop.find_vllm_processes",
            side_effect=KeyboardInterrupt,
        )
        teardown_mock = mocker.patch(
            "rzr_aikit.utils.ray_lifecycle.teardown_ray_if_owned",
            return_value=True,
        )

        with pytest.raises(KeyboardInterrupt):
            stop.stop()

        teardown_mock.assert_called_once()
