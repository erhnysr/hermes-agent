"""Tests for ``hermes egress health`` subcommand."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

from hermes_cli.proxy_cli import cmd_health


def _args(watch=False, timeout=0):
    ns = argparse.Namespace()
    ns.watch = watch
    ns.timeout = timeout
    return ns


def _make_status(pid, listening, tunnel_port=9090, configured=True):
    s = MagicMock()
    s.pid = pid
    s.listening = listening
    s.tunnel_port = tunnel_port
    s.configured = configured
    return s


@contextmanager
def _fake_clock():
    """``time.monotonic`` and ``time.sleep`` on one fake clock: a sleep moves it, nothing waits."""
    now = [0.0]
    with patch("time.monotonic", side_effect=lambda: now[0]), patch(
        "time.sleep", side_effect=lambda seconds: now.__setitem__(0, now[0] + seconds)
    ):
        yield now


@contextmanager
def _env(status, listen=("127.0.0.1", 9090), capture_console=False):
    """Patch the iron-proxy hooks cmd_health depends on.

    ``listen`` is the ``(host, port)`` the daemon binds, as reported by
    ``_probe_target`` — the source of truth for the probe
    host (loopback on macOS/Windows, the docker bridge gateway on Linux).
    """
    patches = [patch("hermes_cli.proxy_cli.ip.get_status", return_value=status)]
    if listen is not None:  # None: leave _probe_target real (no proxy.yaml in the test home)
        patches.append(patch("hermes_cli.proxy_cli.ip._probe_target", return_value=listen))
    console = None
    if capture_console:
        console = MagicMock()
        patches.append(
            patch("hermes_cli.proxy_cli.Console", return_value=console)
        )
    started = [p.start() for p in patches]
    try:
        yield console
    finally:
        for p in patches:
            p.stop()
    del started


def _printed(console) -> str:
    return "\n".join(str(c.args[0]) for c in console.print.call_args_list if c.args)


class TestCmdHealth:
    def test_healthy_returns_0(self):
        with _env(_make_status(pid=1234, listening=True)):
            assert cmd_health(_args()) == 0

    def test_not_running_returns_2(self):
        with _env(_make_status(pid=None, listening=False)):
            assert cmd_health(_args()) == 2

    def test_pid_exists_not_listening_returns_1(self):
        with _env(_make_status(pid=1234, listening=False)):
            assert cmd_health(_args()) == 1

    def test_running_but_unconfigured_returns_2(self):
        """A live daemon whose proxy.yaml or CA is gone is "not configured": exit 2, as the
        exit-code contract says, even while its port still answers."""
        status = _make_status(pid=1234, listening=True, configured=False)
        with _env(status, capture_console=True) as console:
            assert cmd_health(_args()) == 2
        assert "not configured" in _printed(console)

    def test_watch_returns_0_when_healthy(self):
        with _env(_make_status(pid=1234, listening=True)):
            assert cmd_health(_args(watch=True)) == 0

    def test_watch_timeout_returns_nonzero(self):
        with _env(_make_status(pid=None, listening=False)):
            with _fake_clock():
                assert cmd_health(_args(watch=True, timeout=1)) != 0

    def test_timeout_does_not_take_a_probe_made_after_the_deadline(self):
        """The wait between probes stops at the deadline, so a proxy that only comes up after it
        is not reported healthy. Each probe here takes 0.4s: a fixed one-second sleep after the
        probe ending at 1.8s would start the next one at 2.8s, past the 2s deadline."""
        down = _make_status(pid=None, listening=False)
        up = _make_status(pid=1234, listening=True)
        with _env(down), _fake_clock() as now:
            starts = []

            def probe():
                starts.append(now[0])
                now[0] += 0.4
                return up if starts[-1] > 2 else down

            with patch("hermes_cli.proxy_cli.ip.get_status", side_effect=probe):
                assert cmd_health(_args(timeout=2)) == 2
        assert max(starts) <= 2

    def test_timeout_without_watch_polls_until_healthy(self):
        """A positive --timeout without --watch must enter the polling loop,
        not return after a single probe.  An initially-down proxy that comes
        up before the deadline should be reported healthy (exit 0) — this is
        the documented `hermes egress health --timeout N` standalone contract.
        """
        down = _make_status(pid=None, listening=False)
        up = _make_status(pid=1234, listening=True)
        with _env(down):
            with patch(
                "hermes_cli.proxy_cli.ip.get_status",
                side_effect=[down, down, up],
            ) as gs, patch("time.sleep"):
                assert cmd_health(_args(watch=False, timeout=30)) == 0
            # Proves it polled repeatedly rather than probing once and
            # returning the initial down state.
            assert gs.call_count == 3

    def test_timeout_without_watch_returns_nonzero_at_deadline(self):
        """--timeout without --watch that never becomes healthy must poll
        until the deadline and then exit non-zero (not hang, not exit 0)."""
        down = _make_status(pid=None, listening=False)
        # Fake monotonic clock advancing 1s per call so the timeout=3
        # deadline is crossed after a few polls instead of blocking.
        ticks = iter([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        with _env(down):
            with patch(
                "hermes_cli.proxy_cli.ip.get_status", return_value=down
            ) as gs, patch("time.sleep"), patch(
                "time.monotonic", side_effect=lambda: next(ticks)
            ):
                assert cmd_health(_args(watch=False, timeout=3)) == 2
            # Polled more than once before giving up at the deadline.
            assert gs.call_count > 1

    def test_parsed_health_without_timeout_probes_once(self):
        """``hermes egress health`` with no ``--timeout`` parses it as None: one probe, no polling."""
        from hermes_cli.proxy_cli import register_cli

        parser = argparse.ArgumentParser()
        register_cli(parser)
        args = parser.parse_args(["health"])
        down = _make_status(pid=None, listening=False)
        with _env(down), patch("hermes_cli.proxy_cli.ip.get_status", return_value=down) as gs:
            assert args.func(args) == 2
        assert gs.call_count == 1

    def test_watch_keyboard_interrupt_returns_2(self):
        with _env(_make_status(pid=None, listening=False)):
            with patch("time.sleep", side_effect=KeyboardInterrupt):
                assert cmd_health(_args(watch=True)) == 2

    def test_reports_configured_bind_host_not_loopback(self):
        """On Linux the daemon binds the docker bridge; the health output
        must report that address, never a hardcoded 127.0.0.1 (which would
        be an unreachable probe target for a perfectly healthy daemon)."""
        status = _make_status(pid=1234, listening=True, tunnel_port=9070)
        with _env(status, listen=("172.17.0.1", 9070), capture_console=True) as console:
            assert cmd_health(_args()) == 0
        out = _printed(console)
        assert "172.17.0.1:9070" in out
        assert "127.0.0.1" not in out

    def test_not_listening_message_uses_configured_host(self):
        status = _make_status(pid=1234, listening=False, tunnel_port=9070)
        with _env(status, listen=("172.17.0.1", 9070), capture_console=True) as console:
            assert cmd_health(_args()) == 1
        assert "172.17.0.1:9070" in _printed(console)

    def test_falls_back_to_loopback_when_config_absent(self):
        """No proxy.yaml → _probe_target() falls back to loopback, the same
        default get_status() probes, and the daemon is reported unconfigured."""
        status = _make_status(pid=1234, listening=True, tunnel_port=9090, configured=False)
        with _env(status, listen=None, capture_console=True) as console:
            assert cmd_health(_args()) == 2
        assert "127.0.0.1:9090" in _printed(console)
