#!/usr/bin/env python3
"""Loopback process supervisor and zero-swap watcher for tools/ergo_server.

Follows Moonshine's supervision invariants (no request replay, bounded lifetime
restart budget, profile mismatch fail-closed, never spawn a replacement while an
old GPU owner is still alive, alert/fail on nonzero process swap).
"""

from __future__ import annotations

import argparse
import json
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request


class ErgoSupervisor:
    def __init__(
        self,
        command: list[str],
        port: int,
        *,
        restarts: int = 2,
        startup_sec: int = 300,
        shutdown_sec: int = 30,
        backoff_sec: int = 2,
        poll_sec: float = 1.0,
        max_swap_mib: float = 0.0,
        expected_profile: dict | None = None,
    ):
        self.command = command
        self.port = port
        self.limit = restarts
        self.startup_sec = startup_sec
        self.shutdown_sec = shutdown_sec
        self.backoff_sec = backoff_sec
        self.poll_sec = poll_sec
        self.max_swap_mib = max_swap_mib
        self.expected_profile = expected_profile
        self.stop = threading.Event()
        self.child: subprocess.Popen | None = None

    def event(self, name: str, **details) -> None:
        print(json.dumps({"ts": round(time.time(), 3), "event": name, **details}), flush=True)

    def port_free(self) -> bool:
        try:
            with socket.socket() as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind(("127.0.0.1", self.port))
            return True
        except OSError:
            return False

    def poll_health(self) -> tuple[str, dict | None]:
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{self.port}/health", timeout=2.0
            ) as resp:
                data = json.loads(resp.read(8192))
            if data.get("phase") == "quarantined" or data.get("ready") is False:
                return "fault", data
            if self.expected_profile:
                for k, v in self.expected_profile.items():
                    if data.get(k) != v:
                        self.event("profile_mismatch", key=k, expected=v, actual=data.get(k))
                        return "profile_mismatch", data
            swap_mib = float(data.get("vm_swap_mib", 0.0))
            if self.max_swap_mib >= 0.0 and swap_mib > self.max_swap_mib:
                self.event("swap_violation", vm_swap_mib=swap_mib, limit_mib=self.max_swap_mib)
                return "swap_violation", data
            return "ready", data
        except (OSError, ValueError, urllib.error.URLError):
            return "unknown", None

    def retire(self) -> bool:
        if self.child is None:
            return True
        if self.child.poll() is None:
            self.child.terminate()
            try:
                self.child.wait(timeout=self.shutdown_sec)
            except subprocess.TimeoutExpired:
                self.event("shutdown_timeout", pid=self.child.pid)
                return False
        self.event("exited", pid=self.child.pid, returncode=self.child.returncode)
        self.child = None
        return True

    def run(self) -> int:
        attempts = 0
        try:
            while not self.stop.is_set():
                if not self.port_free():
                    self.event("port_occupied", port=self.port)
                    return 1
                self.child = subprocess.Popen(self.command)
                self.event("started", pid=self.child.pid, replacement=attempts, cmd=self.command)
                started = time.monotonic()
                ready = False
                reason = "stopped"

                while not self.stop.is_set():
                    if self.child.poll() is not None:
                        reason = "process_exit"
                        break
                    state, data = self.poll_health()
                    if state == "ready" and not ready:
                        ready = True
                        self.event(
                            "ready",
                            pid=self.child.pid,
                            rss_gib=data.get("vm_rss_gib"),
                            avail_gib=data.get("mem_available_gib"),
                            mzg2=data.get("mzg2"),
                            bundle=data.get("bundle"),
                        )
                    elif state in ("fault", "profile_mismatch", "swap_violation"):
                        reason = state
                        break
                    elif not ready and (time.monotonic() - started) >= self.startup_sec:
                        reason = "startup_timeout"
                        break
                    self.stop.wait(self.poll_sec)

                self.event("retiring", reason=reason)
                if not self.retire():
                    return 1
                if reason in ("profile_mismatch", "swap_violation"):
                    return 1
                if self.stop.is_set():
                    return 0
                if attempts >= self.limit:
                    self.event("restart_budget_exhausted", replacements=attempts)
                    return 1
                attempts += 1
                self.event("backoff", seconds=self.backoff_sec, replacement=attempts)
                self.stop.wait(self.backoff_sec)
            return 0
        finally:
            if self.child is not None:
                self.retire()


def parse_profile(spec: str | None) -> dict | None:
    if not spec:
        return None
    out = {}
    for pair in spec.split(","):
        if not pair.strip():
            continue
        k, v = pair.split("=", 1)
        k, v = k.strip(), v.strip()
        if v == "true":
            out[k] = True
        elif v == "false":
            out[k] = False
        else:
            try:
                out[k] = int(v)
            except ValueError:
                out[k] = v
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Supervise tools/ergo_server with zero-swap guard")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--restarts", type=int, default=2)
    ap.add_argument("--startup-seconds", type=int, default=300)
    ap.add_argument("--max-swap-mib", type=float, default=0.0,
                    help="Fail if server VmSwap exceeds this MiB (0 = strict zero-swap, <0 disables)")
    ap.add_argument("--expect-profile", type=str, default=None,
                    help="Comma-separated key=val checks on /health (e.g. mzg2=true,cache_slots=55)")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    args = ap.parse_args()

    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        ap.error("provide server command after --")

    sup = ErgoSupervisor(
        cmd,
        args.port,
        restarts=args.restarts,
        startup_sec=args.startup_seconds,
        max_swap_mib=args.max_swap_mib,
        expected_profile=parse_profile(args.expect_profile),
    )

    def handle_sig(_signum, _frame):
        sup.stop.set()

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)
    return sup.run()


if __name__ == "__main__":
    sys.exit(main())
