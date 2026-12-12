"""Battery and disk policy for a long recording.

The macOS menu bar reports whether the Mac is on battery and the charge
percent. On Linux, where no capture client supplies those values, the
engine reads ``/sys/class/power_supply`` (:func:`read_battery`). Below 40%
on battery, with the saver on, the session uses the ``small`` Whisper model
and skips the notes model until the machine is plugged in. The saved
settings are not changed. Recording refuses to start when free space on the
data volume is under ``min_free_gb``.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from listn.config import Settings

LOW_BATTERY_PERCENT = 40.0
BATTERY_MODEL = "small"
POWER_SUPPLY_ROOT = Path("/sys/class/power_supply")


class DiskSpaceError(RuntimeError):
    pass


def read_battery(root: Path | None = None) -> tuple[bool, float | None]:
    """``(on_battery, percent)`` from Linux sysfs, or ``(False, None)``.

    The macOS client reports these values with its own API and passes them
    unchanged; Linux has no such client, so the engine asks sysfs before
    choosing the battery-saver model. No battery (a desktop), an unreadable
    tree or an unknown status is *not* an on-battery claim: the saved model
    stays in effect. ``root`` is injectable for tests.
    """
    base = Path(root) if root is not None else POWER_SUPPLY_ROOT
    try:
        entries = list(base.iterdir())
    except OSError:
        return False, None
    discharging = False
    charging = False
    capacities: list[float] = []
    for entry in entries:
        try:
            if (entry / "type").read_text(encoding="utf-8").strip().lower() != "battery":
                continue
        except OSError:
            continue
        try:
            status = (entry / "status").read_text(encoding="utf-8").strip().lower()
        except OSError:
            status = ""
        try:
            capacity = float((entry / "capacity").read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            capacity = None
        if capacity is not None:
            capacities.append(max(0.0, min(100.0, capacity)))
        if status == "discharging":
            discharging = True
        elif status in ("charging", "full"):
            charging = True
    percent = sum(capacities) / len(capacities) if capacities else None
    if discharging:
        return True, percent
    # AC, full, or a battery that reports an unknown state: never force the
    # saver from a missing/ambiguous status. A known percentage is still
    # useful to the caller.
    return False, percent


def free_gb(path: Path) -> float:
    usage = shutil.disk_usage(path)
    return usage.free / (1024 ** 3)


def require_free_space(path: Path, min_gb: float) -> float:
    free = free_gb(path)
    if free < float(min_gb):
        raise DiskSpaceError(
            f"Only {free:.1f} GB is free. listn keeps at least {float(min_gb):.1f} GB before it records."
        )
    return free


def model_for_power(settings: Settings, on_battery: bool, percent: float | None) -> tuple[str, bool]:
    """Return the Whisper model for this session, and whether to run the notes model.

    ``percent`` is 0–100. Unknown charge (``None``) does not force the saver,
    so a desktop or a missing sensor keeps the model you chose.
    """
    low = False
    if on_battery and percent is not None:
        try:
            low = float(percent) < LOW_BATTERY_PERCENT
        except (TypeError, ValueError):
            low = False
    if settings.battery_saver and low:
        return BATTERY_MODEL, False
    return settings.model, True
