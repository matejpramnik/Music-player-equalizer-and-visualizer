from __future__ import annotations

import threading
import time
import traceback
from collections import deque
from typing import Any, Callable, Generic, TypeVar

import pygame
from pygame_gui import UIManager


T = TypeVar("T")


class Result(Generic[T]):
    """
    A minimal Future-like result returned by queued UI operations.
    """
    
    __slots__ = ("_event", "_result", "_exception")

    def __init__(self) -> None:
        self._event = threading.Event()
        self._result: T | None = None
        self._exception: BaseException | None = None

    def _set_result(self, value: T) -> None:
        self._result = value
        self._event.set()

    def _set_exception(self, exc: BaseException) -> None:
        self._exception = exc
        self._event.set()

    def done(self) -> bool:
        return self._event.is_set()

    def result(self, timeout: float | None = None) -> T:
        if not self._event.wait(timeout):
            raise TimeoutError("Result not ready")
        if self._exception is not None:
            raise self._exception
        return self._result  # type: ignore[return-value]


class ThreadSafeUIManager:
    """
    Marshal pygame_gui work to the thread that owns this manager.

    Construct this object and call process_events(), update() and draw_ui()
    from pygame's main thread. Worker threads may enqueue operations with
    run_on_main_thread(), create_element(), call_method() or set_attribute().

    This class does NOT make pygame or pygame_gui safe for concurrent widget
    access. All enqueued widget operations still execute on the main thread.
    Directory scanning, tag reading and other non-pygame I/O belong in workers.

    Queue draining is time-budgeted. A large queue of small widget-building
    operations therefore cannot monopolise an entire frame.
    """

    def __init__(self, window_resolution: tuple[int, int], *, update_drain_budget: float = 0.004, event_drain_budget: float = 0.001, **kwargs: Any,) -> None:
        self._ui_manager = UIManager(window_resolution, **kwargs)
        self._queue: deque[Callable[[], None]] = deque()
        self._queue_lock = threading.Lock()
        self._main_thread_id = threading.get_ident()
        self._update_drain_budget = max(0.0, update_drain_budget)
        self._event_drain_budget = max(0.0, event_drain_budget)

    def run_on_main_thread(self, fn: Callable[[], T]) -> Result[T]:
        """
        Enqueue fn and return a Future-like handle for its result.
        """

        result: Result[T] = Result()
        self._enqueue(lambda: self._invoke_and_store(fn, result))
        return result

    def run_on_main_thread_blocking(self, fn: Callable[[], T], timeout: float | None = None,) -> T:
        """
        Enqueue fn and wait for its result from a worker thread.
        """

        if threading.get_ident() == self._main_thread_id:
            raise RuntimeError("run_on_main_thread_blocking() called from the main thread; "
                               "call fn() directly instead.")
        return self.run_on_main_thread(fn).result(timeout=timeout)

    @staticmethod
    def _invoke_and_store(fn: Callable[[], T], result: Result[T]) -> None:
        try:
            value = fn()
        except BaseException as exc:
            result._set_exception(exc)
        else:
            result._set_result(value)

    def _enqueue(self, fn: Callable[[], None]) -> None:
        with self._queue_lock:
            self._queue.append(fn)

    def _drain(self, time_budget: float | None = None) -> None:
        """
        Execute queued callbacks on the owner thread within a time budget.
        """

        if threading.get_ident() != self._main_thread_id:
            raise RuntimeError("UI queue draining must happen on the main thread")

        started = time.perf_counter()
        while True:
            if (time_budget is not None and time.perf_counter() - started >= time_budget):
                return

            with self._queue_lock:
                if not self._queue:
                    return
                fn = self._queue.popleft()

            try:
                fn()
            except Exception:
                # A failed queued callback must not kill the pygame frame loop.
                traceback.print_exc()

    # ------------------------- main-thread API ------------------------- #

    def process_events(self, event: pygame.event.Event) -> bool:
        self._drain(self._event_drain_budget)
        return self._ui_manager.process_events(event)

    def update(self, time_delta: float) -> None:
        self._drain(self._update_drain_budget)
        self._ui_manager.update(time_delta)

    def draw_ui(self, surface: pygame.Surface) -> None:
        self._ui_manager.draw_ui(surface)

    # ---------------------- worker-safe conveniences ------------------- #

    def create_element(self, element_class: type, *args: Any, **kwargs: Any,) -> Result[Any]:
        def _make() -> Any:
            return element_class(*args, manager=self._ui_manager, **kwargs)

        return self.run_on_main_thread(_make)

    def call_method(self, element: Any, method_name: str, *args: Any, **kwargs: Any,) -> Result[Any]:
        def _call() -> Any:
            return getattr(element, method_name)(*args, **kwargs)

        return self.run_on_main_thread(_call)

    def set_attribute(self, element: Any, name: str, value: Any,) -> Result[None]:
        def _set() -> None:
            setattr(element, name, value)

        return self.run_on_main_thread(_set)

    @property
    def raw(self) -> UIManager:
        """
        Raw UIManager. Use directly only from the pygame/main thread.
        """
        
        return self._ui_manager
