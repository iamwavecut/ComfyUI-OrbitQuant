"""ComfyUI-Manager post-install hook.

ComfyUI-Manager runs this script from the node pack root after installing
``requirements.txt``. The ``orbitquant`` wheel carries its native kernels, so
nothing is downloaded or compiled here: the script reports which kernels this
runtime loads. Without them OrbitQuant uses its Triton or dequantized paths,
so this script never fails the node installation.
"""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys

_PREFIX = "[ComfyUI-OrbitQuant]"
_TIMEOUT_SECONDS = 600


def main() -> int:
    try:
        import orbitquant  # noqa: F401
    except ImportError:
        print(
            f"{_PREFIX} the orbitquant package is not importable; skipping the native "
            "kernel check. Install the node pack requirements first.",
            file=sys.stderr,
        )
        return 0

    try:
        result = subprocess.run(
            [sys.executable, "-m", "orbitquant.cli.main", "kernels-status"],
            capture_output=True,
            text=True,
            timeout=_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"{_PREFIX} the native kernel check did not run: {exc}", file=sys.stderr)
        return 0

    report = None
    with contextlib.suppress(json.JSONDecodeError):
        report = json.loads(result.stdout)
    if result.returncode != 0 or not isinstance(report, dict):
        detail = result.stderr.strip() or result.stdout.strip()
        print(f"{_PREFIX} the native kernel check failed. Detail: {detail}", file=sys.stderr)
        return 0

    libraries = report.get("libraries") or {}
    ready = [backend for backend, library in libraries.items() if library]
    if ready:
        print(f"{_PREFIX} native kernels ready: {', '.join(ready)}.")
    for backend, library in libraries.items():
        if not library:
            detail = (report.get("detail") or {}).get(backend)
            print(
                f"{_PREFIX} no native {backend} kernels in this runtime; packed runtime modes "
                f"will use the Triton or dequantized fallbacks. Detail: {detail}",
                file=sys.stderr,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
