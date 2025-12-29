from __future__ import annotations

import argparse
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Iterable, List

ROOT = Path(__file__).resolve().parent
ASSETS_DIR = ROOT / "assets"
PROCESSED_DIR = ROOT / "processed"


def run_commands(cmds: Iterable[List[str]]) -> None:
    """Run subprocess commands and terminate cleanly on interrupt."""
    procs: list[subprocess.Popen] = [subprocess.Popen(cmd) for cmd in cmds]
    try:
        for proc in procs:
            proc.wait()
    except KeyboardInterrupt:
        for proc in procs:
            proc.terminate()
    finally:
        for proc in procs:
            proc.wait()


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--server-only", action="store_true")
    group.add_argument("--pipeline-only", action="store_true")
    args = parser.parse_args()
    
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    
    # Build command lines for server and pipeline
    root = Path(__file__).resolve().parent
    server_cmd = [
        sys.executable, str(root / "server.py"),
        "--assets-dir", str(ASSETS_DIR),
        "--processed-dir", str(PROCESSED_DIR),
    ]
    pipeline_cmd = [
        sys.executable, str(root / "pipeline" / "main.py"),
        "--processed-dir", str(PROCESSED_DIR),
    ]
    
    if args.server_only:
        run_commands([server_cmd])
        return

    if args.pipeline_only:
        run_commands([pipeline_cmd])
        return

    def launch_browser_with_delay():
        time.sleep(0.6)
        webbrowser.open_new_tab("http://localhost:8000")

    threading.Thread(target=launch_browser_with_delay, daemon=True).start()
    run_commands([server_cmd, pipeline_cmd])
        

if __name__ == "__main__":
    main()
