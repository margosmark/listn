"""Pause a running recording across Linux suspend/resume (logind).

macOS delivers sleep/wake to the menu-bar app. On Linux the equivalent
signal is logind's ``PrepareForSleep(bool)`` on the **system** bus. The tray
already owns an asyncio loop, so it subscribes there and pauses an active
recording before the machine sleeps, then resumes only the pause it caused.

Local-first: one D-Bus signal subscription on this machine, no network and
no audio. A missing system bus, a non-systemd session or dbus-next not being
installed is reported as unavailable and leaves the tray fully working.
"""

from __future__ import annotations

import logging

log = logging.getLogger("listn.tray")

IFACE = "org.freedesktop.login1.Manager"
MEMBER = "PrepareForSleep"
MATCH_RULE = f"type='signal',interface='{IFACE}',member='{MEMBER}'"


def is_sleep_signal(message) -> bool:
    """True only for logind's ``PrepareForSleep`` signal."""
    return (getattr(message, "interface", None) == IFACE
            and getattr(message, "member", None) == MEMBER)


def sleep_action(*, sleeping: bool, recording: bool,
                 paused_for_sleep: bool) -> str | None:
    """``pause`` / ``resume`` / ``None`` for one logind transition.

    A recording the user had already paused before sleep is left paused;
    only a pause this watcher caused is resumed on wake.
    """
    if sleeping:
        return "pause" if recording else None
    return "resume" if paused_for_sleep else None


class SleepWatcher:
    """Subscribe to logind and call ``on_change(sleeping: bool)``.

    ``bus`` is injectable for tests; production connects to the system bus.
    """

    def __init__(self, on_change, bus=None):
        self._on_change = on_change
        self._bus = bus
        self._owns_bus = bus is None
        self.started = False
        self.reason: str | None = None

    async def start(self) -> bool:
        try:
            from dbus_next import Message
            from dbus_next.aio import MessageBus
            from dbus_next.constants import BusType

            if self._bus is None:
                self._bus = await MessageBus(bus_type=BusType.SYSTEM).connect()
            self._bus.add_message_handler(self._handle)
            reply = await self._bus.call(Message(
                destination="org.freedesktop.DBus", path="/org/freedesktop/DBus",
                interface="org.freedesktop.DBus", member="AddMatch",
                signature="s", body=[MATCH_RULE]))
            error = getattr(reply, "error_name", None) if reply is not None else None
            if error:
                raise RuntimeError(error)
            self.started = True
            self.reason = None
            return True
        except Exception as exc:
            self.started = False
            self.reason = f"{type(exc).__name__}: {exc}"
            log.info("suspend pause unavailable: %s", self.reason)
            return False

    def _handle(self, message) -> bool:
        if not is_sleep_signal(message):
            return False
        try:
            sleeping = bool(message.body[0])
        except (IndexError, TypeError):
            return True
        try:
            self._on_change(sleeping)
        except Exception:  # a sleep event must never take the tray down
            log.exception("sleep handler failed")
        return True

    async def close(self) -> None:
        bus, self._bus = self._bus, None
        self.started = False
        if bus is not None and self._owns_bus:
            try:
                bus.disconnect()
            except Exception:
                pass
