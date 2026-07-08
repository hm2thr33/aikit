"""
Track ownership of a Ray cluster implicitly started by `model run`.

vLLM starts a Ray cluster on its own when tensor parallelism needs one and
none is running. That cluster used to outlive `model stop` (orphaned raylet).
`model run` marks the ownership with a marker file; `model stop` tears the
cluster down only when the marker is present, so clusters started explicitly
via `cluster run` are never touched.
"""
import os

MARKER_PATH = "/tmp/rzr_aikit_ray_owned"


def raylet_running() -> bool:
    """Return True when a raylet process is running on this machine."""
    import psutil

    for process in psutil.process_iter(["name", "cmdline", "status"]):
        try:
            if process.info.get("status") == psutil.STATUS_ZOMBIE:
                # A <defunct> raylet is dead; counting it as running would
                # make `model run` skip the ownership marker.
                continue
            if "raylet" in (process.info["name"] or ""):
                return True
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return False


def mark_ray_owned() -> None:
    """Record that the Ray cluster was started implicitly by `model run`."""
    with open(MARKER_PATH, "w") as marker_file:
        marker_file.write(str(os.getpid()))


def teardown_ray_if_owned() -> bool:
    """Stop Ray if `model run` owns it. Returns True when a teardown happened."""
    if not os.path.exists(MARKER_PATH):
        return False
    import subprocess

    subprocess.run(["ray", "stop"], check=False)
    os.remove(MARKER_PATH)
    return True
