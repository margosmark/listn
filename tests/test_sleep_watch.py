import asyncio
from types import SimpleNamespace

from listn.sleep_watch import (MATCH_RULE, SleepWatcher, is_sleep_signal,
                               sleep_action)
from listn.tray import PAUSED, RECORDING, UNREACHABLE, TrayController, TrayStatus


class Message:
    def __init__(self, sleeping=True, interface="org.freedesktop.login1.Manager",
                 member="PrepareForSleep", body=None):
        self.interface = interface
        self.member = member
        self.body = [sleeping] if body is None else body


class FakeBus:
    def __init__(self, reply=None):
        self.handlers = []
        self.calls = []
        self.reply = reply if reply is not None else SimpleNamespace()
        self.disconnected = False

    def add_message_handler(self, handler):
        self.handlers.append(handler)

    async def call(self, message):
        self.calls.append(message)
        return self.reply

    def disconnect(self):
        self.disconnected = True


def test_sleep_action_matrix():
    assert sleep_action(sleeping=True, recording=True, paused_for_sleep=False) == "pause"
    assert sleep_action(sleeping=True, recording=False, paused_for_sleep=True) is None
    assert sleep_action(sleeping=False, recording=False, paused_for_sleep=True) == "resume"
    # A user-paused recording is not ours to resume.
    assert sleep_action(sleeping=False, recording=False, paused_for_sleep=False) is None


def test_only_logind_prepare_for_sleep_is_a_sleep_signal():
    assert is_sleep_signal(Message())
    assert not is_sleep_signal(Message(member="PrepareForShutdown"))
    assert not is_sleep_signal(Message(interface="org.example.Other"))


def test_handler_calls_back_with_both_transitions():
    seen = []
    watcher = SleepWatcher(seen.append, bus=FakeBus())
    assert watcher._handle(Message(True)) is True
    assert watcher._handle(Message(False)) is True
    assert seen == [True, False]


def test_handler_ignores_other_signals_and_bad_bodies():
    seen = []
    watcher = SleepWatcher(seen.append, bus=FakeBus())
    assert watcher._handle(Message(interface="org.example.Other")) is False
    assert watcher._handle(Message(body=[])) is True
    assert seen == []


def test_a_failing_callback_never_escapes():
    def boom(_sleeping):
        raise RuntimeError("boom")

    assert SleepWatcher(boom, bus=FakeBus())._handle(Message()) is True


def test_start_subscribes_with_the_documented_match_rule():
    async def scenario():
        bus = FakeBus()
        watcher = SleepWatcher(lambda _s: None, bus=bus)
        assert await watcher.start() is True
        assert watcher.started is True
        assert bus.handlers == [watcher._handle]
        assert len(bus.calls) == 1
        assert bus.calls[0].body == [MATCH_RULE]
        await watcher.close()
        assert watcher.started is False
        # An injected bus belongs to the caller and must not be disconnected.
        assert bus.disconnected is False

    asyncio.run(scenario())


def test_start_failure_is_reported_and_not_fatal():
    async def scenario():
        bus = FakeBus(SimpleNamespace(
            error_name="org.freedesktop.DBus.Error.AccessDenied"))
        watcher = SleepWatcher(lambda _s: None, bus=bus)
        assert await watcher.start() is False
        assert watcher.started is False
        assert "AccessDenied" in watcher.reason

    asyncio.run(scenario())


def test_tray_pauses_on_sleep_and_resumes_only_its_own_pause():
    controller = TrayController.__new__(TrayController)
    controller.status = TrayStatus(state=RECORDING)
    controller._paused_for_sleep = False
    calls = []

    def pause():
        calls.append("pause")
        controller.status = TrayStatus(state=PAUSED)

    def resume():
        calls.append("resume")
        controller.status = TrayStatus(state=RECORDING)

    controller.pause = pause
    controller.resume = resume

    controller.on_sleep(True)
    assert calls == ["pause"] and controller._paused_for_sleep is True
    # A duplicate sleep signal while already paused does not pause twice.
    controller.on_sleep(True)
    assert calls == ["pause"]
    controller.on_sleep(False)
    assert calls == ["pause", "resume"] and controller._paused_for_sleep is False
    # Wake after our own resume is a no-op.
    controller.on_sleep(False)
    assert calls == ["pause", "resume"]


def test_a_pause_the_server_refused_is_not_resumed_on_wake():
    controller = TrayController.__new__(TrayController)
    controller.status = TrayStatus(state=RECORDING)
    controller._paused_for_sleep = False
    calls = []

    def pause():
        calls.append("pause")
        controller.status = TrayStatus(state=UNREACHABLE)

    controller.pause = pause
    controller.resume = lambda: calls.append("resume")

    controller.on_sleep(True)
    assert controller._paused_for_sleep is False
    controller.on_sleep(False)
    assert calls == ["pause"]
