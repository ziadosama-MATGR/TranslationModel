"""Run the whole demo in one window.

    .venv\\Scripts\\python scripts\\run_demo.py [client options, e.g. --save-audio debug_audio]

The translation model and the gateway run in the background with their output in logs/.
The client runs here; quitting it (Q or Esc) stops everything.
"""
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from start_llm import build_command

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"


def listening(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def model_loaded() -> bool:
    """llama-server opens its port before the model has finished loading."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        return opener.open("http://127.0.0.1:8080/health", timeout=2).status == 200
    except OSError:
        return False


def start(name: str, command: list[str], ready) -> subprocess.Popen:
    log_path = LOGS / f"{name}.log"
    print(f"starting {name} ...", flush=True)
    with open(log_path, "w") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + 300
    while not ready():
        if process.poll() is not None or time.monotonic() > deadline:
            tail = log_path.read_text(errors="replace").splitlines()[-15:]
            stop(process)
            sys.exit("\n".join([f"{name} did not start. End of {log_path}:", *tail]))
        time.sleep(1)
    return process


def stop(process: subprocess.Popen) -> None:
    """Stop a process we started, including any children, by its process id."""
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True)
    else:
        process.terminate()
    process.wait()


def main() -> None:
    LOGS.mkdir(exist_ok=True)
    busy = [port for port in (8080, 8000) if listening(port)]
    if busy:
        sys.exit(f"port {busy} already in use: the demo (or something else) is still running")
    started = []
    try:
        started.append(start("translation-model", build_command(), model_loaded))
        started.append(start("server", [sys.executable, "-u", "-m", "server.main"], lambda: listening(8000)))
        subprocess.call([sys.executable, "-m", "client_sim.client", *sys.argv[1:]], cwd=ROOT)
    except KeyboardInterrupt:
        pass
    finally:
        for process in reversed(started):
            stop(process)
        if started:
            print("demo stopped")


if __name__ == "__main__":
    main()
