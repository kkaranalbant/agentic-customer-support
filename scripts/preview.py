"""Launch the local Ollama preview from the repository root."""

import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen


def main():
    if not Path(".env").exists():
        subprocess.run([sys.executable, "scripts/init_env.py"], check=True)
    env = dict(os.environ)
    for line in Path(".env").read_text().splitlines():
        key, _, value = line.partition("=")
        if key in {"DEMO_TOKEN_1", "DEMO_TOKEN_2", "OLLAMA_MODEL"}:
            env.setdefault(key, value)
    env.setdefault("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    env.setdefault("EMBEDDING_PROVIDER", "ollama")
    env["API_URL"] = "http://127.0.0.1:8765"
    children = []
    try:
        backend = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app.preview:build",
                "--factory",
                "--host",
                "127.0.0.1",
                "--port",
                "8765",
            ],
            env=env,
        )
        children.append(backend)
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if backend.poll() is not None:
                raise SystemExit("Preview API exited during startup")
            try:
                with urlopen(env["API_URL"] + "/ready", timeout=2) as response:
                    if response.status == 200:
                        break
            except (URLError, TimeoutError):
                time.sleep(0.5)
        else:
            raise SystemExit("Preview was not ready within three minutes")
        frontend = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                "frontend/dashboard.py",
                "--server.address",
                "127.0.0.1",
                "--server.port",
                "8766",
                "--server.headless",
                "true",
            ],
            env=env,
        )
        children.append(frontend)
        print("Open http://127.0.0.1:8766 and use DEMO_TOKEN_1 from .env", flush=True)
        while all(child.poll() is None for child in children):
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for child in reversed(children):
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=15)


if __name__ == "__main__":
    main()
