from pathlib import Path

from listn.config import Settings
from listn.engine import Engine
from listn.power import read_battery

from .conftest import MAC_DEVICES, FakeSD


def battery(root: Path, name="BAT0", *, kind="Battery", status="Discharging",
            capacity="37"):
    supply = root / name
    supply.mkdir()
    (supply / "type").write_text(kind)
    (supply / "status").write_text(status)
    (supply / "capacity").write_text(capacity)
    return supply


def test_no_power_supply_tree_is_not_an_on_battery_claim(tmp_path):
    assert read_battery(tmp_path / "missing") == (False, None)


def test_ac_adapter_only_is_not_a_battery(tmp_path):
    (tmp_path / "AC").mkdir()
    (tmp_path / "AC" / "type").write_text("Mains")
    assert read_battery(tmp_path) == (False, None)


def test_discharging_battery_reports_on_battery_and_percent(tmp_path):
    battery(tmp_path, status="Discharging", capacity="37")
    assert read_battery(tmp_path) == (True, 37.0)


def test_charging_and_full_are_on_ac(tmp_path):
    battery(tmp_path, status="Charging", capacity="80")
    assert read_battery(tmp_path) == (False, 80.0)


def test_unknown_status_does_not_force_the_saver(tmp_path):
    battery(tmp_path, status="Unknown", capacity="50")
    assert read_battery(tmp_path) == (False, 50.0)


def test_multiple_batteries_use_the_mean_percentage(tmp_path):
    battery(tmp_path, "BAT0", status="Discharging", capacity="20")
    battery(tmp_path, "BAT1", status="Discharging", capacity="40")
    assert read_battery(tmp_path) == (True, 30.0)


def test_unreadable_capacity_is_ignored(tmp_path):
    battery(tmp_path, status="Discharging", capacity="not-a-number")
    assert read_battery(tmp_path) == (True, None)


def test_engine_reads_host_battery_when_the_client_omits_it(
        data_dir, fake_factory, monkeypatch):
    monkeypatch.setattr("listn.power.read_battery", lambda: (True, 12.0))
    engine = Engine(sd=FakeSD(MAC_DEVICES, speed=40.0),
                    transcriber_factory=fake_factory)
    chosen = Settings(device="Aggregate", model="tiny", summarize_after=True,
                      battery_saver=True, chunk_seconds=2.0)
    session = engine.start_live(chosen)
    try:
        assert session.settings.model == "small"
        assert session.settings.summarize_after is False
    finally:
        engine.stop_live(wait=True)


def test_an_explicit_client_state_beats_the_host_probe(
        data_dir, fake_factory, monkeypatch):
    # macOS sends on_battery=False while charging even if a Linux-style
    # probe would disagree; the explicit client value must win.
    monkeypatch.setattr("listn.power.read_battery", lambda: (True, 12.0))
    engine = Engine(sd=FakeSD(MAC_DEVICES, speed=40.0),
                    transcriber_factory=fake_factory)
    chosen = Settings(device="Aggregate", model="tiny", summarize_after=True,
                      battery_saver=True, chunk_seconds=2.0)
    session = engine.start_live(chosen, on_battery=False, battery_percent=100)
    try:
        assert session.settings.model == "tiny"
        assert session.settings.summarize_after is True
    finally:
        engine.stop_live(wait=True)
