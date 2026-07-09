from rich import print
import psutil


from rzr_aikit import model_app

# A unique string to identify the VLLM process.
# VLLM is often launched with a command containing "vllm.entrypoints",
# making this a reliable identifier.
VLLM_IDENTIFIER = "bin/vllm"


def find_vllm_processes():
    """
    Finds all running processes that match the VLLM_IDENTIFIER.

    Returns:
        A list of psutil.Process objects matching the identifier.
    """
    found_processes = []
    for process in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            # Check if the process's command line contains the identifier
            if process.info["cmdline"] and any(
                VLLM_IDENTIFIER in arg for arg in process.info["cmdline"]
            ):
                found_processes.append(process)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            # Some processes might be gone or inaccessible, just skip them
            pass
    return found_processes


def stop_process(process: psutil.Process):
    """
    Stops a process and its children gracefully, with a fallback to force kill.
    """
    try:
        pid = process.pid
        print(f"--> Found VLLM process with PID: {pid}")

        # Collect the whole tree first: tensor-parallel serving spawns
        # EngineCore workers that hold GPU memory and are not stopped by
        # terminating the parent alone.
        procs = [process]
        try:
            procs += process.children(recursive=True)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

        print(f"--> Attempting to terminate process {pid} gracefully...")
        for proc in procs:
            try:
                proc.terminate()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass

        gone, alive = psutil.wait_procs(procs, timeout=15)
        if alive:
            print(
                f"!! {len(alive)} process(es) did not terminate gracefully. "
                f"Forcing kill: {[p.pid for p in alive]}"
            )
            for proc in alive:
                try:
                    proc.kill()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            # Bounded wait: without an init process a killed child can stay
            # a zombie forever, and an unbounded wait() would hang here.
            gone, alive = psutil.wait_procs(alive, timeout=10)

        if alive:
            print(
                f"!! {len(alive)} process(es) still listed after SIGKILL "
                f"(zombie or stuck in the kernel); not waiting further: {[p.pid for p in alive]}"
            )
        else:
            print(f"--> Process {pid} stopped successfully.")

    except Exception as e:
        print(f"!! An error occurred while trying to stop process {pid}: {e}")


@model_app.command(
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
    add_help_option=True,
)
def stop():
    """
    Terminate a running model inference server.

    This command searches for and stops all running vLLM server processes. It
    attempts a graceful shutdown first (SIGTERM), waiting up to 15 seconds. If the
    process doesn't terminate gracefully, it will force kill (SIGKILL). If multiple
    vLLM servers are running, all will be stopped sequentially.

    Examples:

        $ rzr-aikit model stop
    """
    print("Searching for running VLLM processes...")
    try:
        vllm_processes = find_vllm_processes()

        if not vllm_processes:
            print("No running VLLM processes found.")
        elif len(vllm_processes) == 1:
            stop_process(vllm_processes[0])
        else:
            print(f"!! Found {len(vllm_processes)} VLLM processes. stop them one by one")
            for proc in vllm_processes:
                try:
                    print(f"  - PID: {proc.pid}")
                    stop_process(proc)
                except Exception:
                    pass
    finally:
        from rzr_aikit.utils.ray_lifecycle import teardown_ray_if_owned

        if teardown_ray_if_owned():
            print("--> Stopped the Ray cluster that was started by 'model run'.")
