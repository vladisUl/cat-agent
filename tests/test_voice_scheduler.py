from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from litert_agent.core_scheduler import (
    DEFAULT_EVENT_PRIORITY,
    HARDWARE_EVENT_PRIORITY,
    MANAGER_PRIORITY,
)
from litert_agent.voice_scheduler import (
    VOICE_PRIORITY,
    VOICE_REQUEST_LABEL,
    VoiceCoreScheduler,
)


class VoiceSchedulerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.scheduler = VoiceCoreScheduler(SimpleNamespace())

    def tearDown(self) -> None:
        self.scheduler._executor.shutdown(wait=True, cancel_futures=True)

    def test_voice_outranks_normal_user_request(self) -> None:
        self.scheduler.submit_user("обычный запрос")
        self.scheduler.submit_voice("голосовой запрос")

        first = self.scheduler._take_next_request()
        second = self.scheduler._take_next_request()

        assert first is not None
        assert second is not None
        self.assertEqual(first.label, VOICE_REQUEST_LABEL)
        self.assertEqual(first.priority, VOICE_PRIORITY)
        self.assertEqual(first.payload, "голосовой запрос")
        self.assertEqual(second.label, "user")
        self.assertEqual(second.priority, MANAGER_PRIORITY)

    def test_voice_timeout_resets_only_existing_voice_without_inference(self):
        runtime = Mock()
        human = Mock()
        self.scheduler._contexts["voice"] = runtime
        self.scheduler._contexts["human:tui"] = human
        self.scheduler.submit_voice("/voice-timeout")
        request = self.scheduler._take_next_request()
        with self.assertRaises(StopIteration) as done:
            next(self.scheduler._steps(request))
        self.assertEqual(done.exception.value.kind, "silent")
        runtime.reset_for_new_session.assert_called_once()
        runtime.user_message_steps.assert_not_called()
        human.reset_for_new_session.assert_not_called()

    def test_voice_priority_is_highest_core_priority(self) -> None:
        self.assertLess(VOICE_PRIORITY, MANAGER_PRIORITY)
        self.assertLess(VOICE_PRIORITY, HARDWARE_EVENT_PRIORITY)
        self.assertLess(VOICE_PRIORITY, DEFAULT_EVENT_PRIORITY)


if __name__ == "__main__":
    unittest.main()
