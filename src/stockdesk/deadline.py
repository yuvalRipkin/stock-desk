"""A total wall-clock deadline for a blocking call.

The OpenAI client's timeout is per network read (httpx): a connection that keeps sending bytes,
or one stuck where the read timeout does not apply, can hold a call far past it, and a long CLI
run (an eval, a re-judge, a smoke set) then hangs with no error. call_with_deadline runs the
call in a daemon thread and gives up after `seconds`: the caller gets DeadlineExceeded, records
it, and moves on; the abandoned thread cannot keep the process from exiting.
"""

import threading
from collections.abc import Callable
from typing import Any


class DeadlineExceeded(TimeoutError):
    """The call did not finish within its deadline."""


def call_with_deadline[T](fn: Callable[[], T], seconds: float, what: str = "call") -> T:
    """fn(), or DeadlineExceeded after `seconds`. fn's own exception is re-raised."""
    outcome: dict[str, Any] = {}
    done = threading.Event()

    def run() -> None:
        try:
            outcome["value"] = fn()
        except BaseException as e:  # noqa: BLE001 - handed back to the caller below
            outcome["error"] = e
        finally:
            done.set()

    threading.Thread(target=run, name=f"deadline:{what}", daemon=True).start()
    if not done.wait(seconds):
        raise DeadlineExceeded(f"{what} did not finish within {seconds:g} s")
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]  # type: ignore[no-any-return]
