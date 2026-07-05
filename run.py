#!/usr/bin/env python3
"""Start PlantMind AI — API + frontend on an available local port."""

import socket
import subprocess
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "backend"
VENV_PYTHON = BACKEND / "venv" / "Scripts" / "python.exe"
if not VENV_PYTHON.exists():
    VENV_PYTHON = BACKEND / "venv" / "bin" / "python"

HOST = "127.0.0.1"
PREFERRED_PORTS = (8000, 8080, 8888, 9000, 5000, 3000)


def find_free_port(host: str) -> int:
    for port in PREFERRED_PORTS:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, port))
                return port
            except OSError:
                continue
    # Last resort: let the OS assign any free port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return sock.getsockname()[1]


def main() -> None:
    if not VENV_PYTHON.exists():
        print("Virtual environment not found. Run setup first:")
        print(f"  cd {BACKEND}")
        print("  python -m venv venv")
        print("  venv\\Scripts\\pip install -r requirements.txt   (Windows)")
        print("  source venv/bin/activate && pip install -r requirements.txt   (macOS/Linux)")
        sys.exit(1)

    port = find_free_port(HOST)
    url = f"http://{HOST}:{port}"

    if port != 8000:
        print(f"Port 8000 is busy — using port {port} instead.")

    print(f"Starting PlantMind AI at {url}")
    print("Press Ctrl+C to stop.\n")
    webbrowser.open(url)

    subprocess.run(
        [
            str(VENV_PYTHON),
            "-m",
            "uvicorn",
            "main:app",
            "--host",
            HOST,
            "--port",
            str(port),
            "--reload",
        ],
        cwd=BACKEND,
    )


if __name__ == "__main__":
    main()
