"""Find RMCProfile programs, optionally via its setup script.

On Windows RMCProfile ships RMCProfile_setup.bat, which sets PATH (and other
variables) for the current terminal. setup_env() runs that script in a
throw-away cmd, reads back the resulting environment, and returns it so
subprocess calls can use it without the user opening a special terminal.
"""
from __future__ import annotations

import os
import pathlib
import shutil
import subprocess


def setup_env(setup_script=None) -> dict:
    env = dict(os.environ)
    if not setup_script:
        return env
    p = pathlib.Path(setup_script)
    if not p.exists():
        raise FileNotFoundError(f"setup script not found: {p}")
    if os.name == "nt":
        cmd = f'call "{p}" >NUL 2>&1 && set'
        out = subprocess.run(["cmd", "/d", "/c", cmd], capture_output=True, text=True,
                             cwd=p.parent, stdin=subprocess.DEVNULL, timeout=120).stdout
    else:  # a shell setup script on macOS / Linux
        out = subprocess.run(["bash", "-c", f'source "{p}" >/dev/null 2>&1; env'],
                             capture_output=True, text=True, cwd=p.parent, timeout=120).stdout
    for line in out.splitlines():
        k, sep, v = line.partition("=")
        if sep and k:
            env[k] = v
    # Add the package's exe folder and every folder holding shared libraries
    # (.dll / .so / .dylib), in case the setup script only sets them for an
    # interactive shell. Missing DLLs make rmcprofile.exe exit with 3221225781.
    extra = [p.parent / "exe"]
    for pat in ("*.dll", "*.so*", "*.dylib"):
        extra += sorted({f.parent for f in p.parent.rglob(pat)})
    key = "Path" if "Path" in env and "PATH" not in env else "PATH"
    have = env.get(key, "")
    add = [str(d) for d in dict.fromkeys(extra) if d.is_dir() and str(d) not in have]
    env[key] = os.pathsep.join(add + [have])
    if os.name != "nt":
        env["LD_LIBRARY_PATH"] = os.pathsep.join(add + [env.get("LD_LIBRARY_PATH", "")])
    return env


WINDOWS_EXIT = {3221225781: "a required DLL was not found (0xC0000135)",
                3221225477: "access violation / crash (0xC0000005)",
                3221225725: "stack overflow (0xC00000FD)"}


def explain_exit(code: int) -> str:
    return WINDOWS_EXIT.get(code, "")


def find_program(name: str, env: dict | None = None) -> str:
    """Full path to an RMCProfile program (rmcprofile, gaussdist, …)."""
    if pathlib.Path(name).is_file():
        return str(name)
    path = (env or os.environ).get("PATH") or (env or os.environ).get("Path")
    found = shutil.which(name, path=path)
    if not found:
        raise FileNotFoundError(
            f"'{name}' not found. Give the RMCProfile setup script (RMCProfile_setup.bat) "
            f"or the full path to {name}.exe")
    return found
