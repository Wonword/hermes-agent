"""Test interrupt propagation from parent to child agents.

Reproduces the CLI scenario: user sends a message while delegate_task is
running, main thread calls parent.interrupt(), child should stop.
"""

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent import chat_completion_helpers as cch
from tests._fixtures.fake_clock import FakeClock
from tools.context import get_interrupt_reason, set_interrupt, is_interrupted


class TestInterruptPropagationToChild(unittest.TestCase):
    """Verify interrupt propagates from parent to child agent."""

    def setUp(self):
        set_interrupt(False)

    def tearDown(self):
        set_interrupt(False)

    def _make_bare_agent(self):
        """Create a bare AIAgent via __new__ with all interrupt-related attrs."""
        from run_agent import AIAgent
        agent = AIAgent.__new__(AIAgent)
        agent._interrupt_requested = False
        agent._interrupt_message = None
        agent._hard_interrupt_requested = threading.Event()
        agent._execution_thread_id = None
        agent._interrupt_thread_signal_pending = False
        agent._active_children = []
        agent._active_children_lock = threading.Lock()
        agent.quiet_mode = True
        # Provider/model/base_url are read by stale-timeout resolution paths;
        # the specific values don't matter for interrupt tests.
        agent.provider = "openrouter"
        agent.model = "test/model"
        agent._base_url = "http://localhost:1234"
        return agent

    def test_parent_interrupt_sets_child_flag(self):
        """When parent.interrupt() is called, child._interrupt_requested should be set."""
        parent = self._make_bare_agent()
        child = self._make_bare_agent()

        parent._active_children.append(child)

        parent.interrupt("new user message")

        assert parent._interrupt_requested is True
        assert child._interrupt_requested is True
        assert child._interrupt_message == "new user message"
        assert is_interrupted() is False
        assert parent._interrupt_thread_signal_pending is True

    def test_hard_cancel_is_explicit_atomic_and_propagated(self):
        parent = self._make_bare_agent()
        child = self._make_bare_agent()
        parent._active_children.append(child)

        parent.interrupt("Stop requested", hard_cancel=True)

        assert parent._hard_interrupt_requested.is_set()
        assert child._hard_interrupt_requested.is_set()
        parent.clear_interrupt()
        assert not parent._hard_interrupt_requested.is_set()

    def test_message_interrupt_does_not_set_hard_cancel(self):
        agent = self._make_bare_agent()

        agent.interrupt("new user message")

        assert agent._interrupt_requested is True
        assert not agent._hard_interrupt_requested.is_set()

    def test_message_interrupt_records_source_without_user_text(self):
        agent = self._make_bare_agent()
        agent._execution_thread_id = threading.current_thread().ident

        agent.interrupt("private follow-up text")

        assert get_interrupt_reason() == "user sent a new message"
        assert "private follow-up text" not in get_interrupt_reason()

    def test_hard_interrupt_does_not_expose_diagnostic_message(self):
        agent = self._make_bare_agent()
        agent._execution_thread_id = threading.current_thread().ident

        agent.hard_interrupt("PRIVATE_CALLER_DETAIL")

        assert get_interrupt_reason() == "explicit stop requested"
        assert "PRIVATE_CALLER_DETAIL" not in get_interrupt_reason()

    def test_hard_interrupt_records_explicit_safe_tool_reason(self):
        agent = self._make_bare_agent()
        agent._execution_thread_id = threading.current_thread().ident

        agent.hard_interrupt(
            "PRIVATE_CALLER_DETAIL",
            tool_reason="background review superseded",
        )

        assert get_interrupt_reason() == "background review superseded"

    def test_active_turn_redirect_does_not_set_hard_cancel(self):
        agent = self._make_bare_agent()
        agent._model_request_active = threading.Event()
        agent._model_request_active.set()
        agent._pending_redirect = None

        assert agent.redirect("new correction") is True

        assert agent._interrupt_requested is True
        assert agent._interrupt_message is None
        assert not agent._hard_interrupt_requested.is_set()

    def test_child_clear_interrupt_at_start_clears_thread(self):
        """child.clear_interrupt() at start of run_conversation clears the
        bound execution thread's interrupt flag.
        """
        child = self._make_bare_agent()
        child._interrupt_requested = True
        child._interrupt_message = "msg"
        child._execution_thread_id = threading.current_thread().ident

        # Interrupt for current thread is set
        set_interrupt(True)
        assert is_interrupted() is True

        # child.clear_interrupt() clears both instance flag and thread flag
        child.clear_interrupt()
        assert child._interrupt_requested is False
        assert is_interrupted() is False

    def test_interrupt_during_child_api_call_detected(self):
        """Interrupt set during _interruptible_api_call is detected within 0.5s.

        The poll loop's waits pass on a virtual clock, so the bound measures how often the
        loop looks at the flag and not how promptly the host schedules this process."""
        child = self._make_bare_agent()
        child.api_mode = "chat_completions"
        child.log_prefix = ""
        child._client_kwargs = {"api_key": "test", "base_url": "http://localhost:1234"}

        # Mock a slow API call
        mock_client = MagicMock()
        in_call, answered = threading.Event(), threading.Event()
        def slow_api_call(**kwargs):
            in_call.set()
            answered.wait(10)  # answers after 5 virtual seconds (see PolledWorker)
            return MagicMock()
        mock_client.chat.completions.create = slow_api_call
        mock_client.close = MagicMock()
        child.client = mock_client

        with pytest.MonkeyPatch.context() as mp:
            clock = FakeClock(mp)
            clock.freeze("2026-01-01T00:00:00+00:00")
            clock.install(cch)
            start = clock.monotonic_now
            workers = []

            class PolledWorker(threading.Thread):
                """The real request worker; only the caller's timed join is virtual."""

                def start(self):
                    workers.append(self)
                    super().start()

                def join(self, timeout=None):
                    assert in_call.wait(10), "the API call never started"
                    clock.advance(timeout)
                    elapsed = clock.monotonic_now - start
                    if elapsed >= 0.2 and not child._interrupt_requested:
                        # Set interrupt after 0.2s from another thread
                        t = threading.Thread(target=child.interrupt, args=("stop!",), daemon=True)
                        t.start()
                        t.join(10)
                    if elapsed >= 5:  # Would take 5s normally
                        answered.set()
                        super().join(10)

            names = {name: getattr(threading, name) for name in threading.__all__}
            mp.setattr(cch, "threading", SimpleNamespace(**{**names, "Thread": PolledWorker}))
            try:
                child._interruptible_api_call({"model": "test", "messages": []})
                self.fail("Should have raised InterruptedError")
            except InterruptedError:
                elapsed = clock.monotonic_now - start
                # Should detect within ~0.5s (0.2s delay + 0.3s poll interval)
                assert elapsed <= 0.5, f"Took {elapsed:.2f}s to detect interrupt (expected <= 0.5s)"
                assert not answered.is_set(), "the call was waited out, not interrupted"
            finally:
                answered.set()
                for worker in workers:
                    threading.Thread.join(worker, 10)
                set_interrupt(False)


class TestPerThreadInterruptIsolation(unittest.TestCase):
    """Verify that interrupting one agent does NOT affect another agent's thread.

    This is the core fix for the gateway cross-session interrupt leak:
    multiple agents run in separate threads within the same process, and
    interrupting agent A must not kill agent B's running tools.
    """

    def setUp(self):
        set_interrupt(False)

    def tearDown(self):
        set_interrupt(False)

    def test_interrupt_only_affects_target_thread(self):
        """set_interrupt(True, tid) only makes is_interrupted() True on that thread."""
        results = {}
        registered = threading.Barrier(3)  # both agents and this test
        delivered = threading.Event()

        def thread_a():
            """Agent A's execution thread — will be interrupted."""
            tid = threading.current_thread().ident
            results["a_tid"] = tid
            registered.wait(timeout=10)
            assert delivered.wait(10)  # the interrupt has arrived
            results["a_interrupted"] = is_interrupted()

        def thread_b():
            """Agent B's execution thread — should NOT be affected."""
            tid = threading.current_thread().ident
            results["b_tid"] = tid
            registered.wait(timeout=10)
            assert delivered.wait(10)
            results["b_interrupted"] = is_interrupted()

        ta = threading.Thread(target=thread_a)
        tb = threading.Thread(target=thread_b)
        ta.start()
        tb.start()

        # Both threads have registered their TIDs and stay alive until delivery
        registered.wait(timeout=10)

        # Interrupt ONLY thread A (simulates gateway interrupting agent A)
        set_interrupt(True, results["a_tid"])
        delivered.set()

        ta.join(timeout=10)
        tb.join(timeout=10)
        set_interrupt(False, results["a_tid"])

        assert results["a_interrupted"] is True, "Thread A should see the interrupt"
        assert results["b_interrupted"] is False, "Thread B must NOT see thread A's interrupt"

    def test_clear_interrupt_only_clears_target_thread(self):
        """Clearing one thread's interrupt doesn't clear another's."""
        tid_a = 99990001
        tid_b = 99990002
        set_interrupt(True, tid_a)
        set_interrupt(True, tid_b)

        # Clear only A
        set_interrupt(False, tid_a)

        # Simulate checking from thread B's perspective
        from tools.context import _interrupted_threads, _lock
        with _lock:
            assert tid_a not in _interrupted_threads
            assert tid_b in _interrupted_threads

        # Cleanup
        set_interrupt(False, tid_b)


if __name__ == "__main__":
    unittest.main()
