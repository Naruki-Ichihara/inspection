"""Reading a volume in a worker thread, with progress and cancelling."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from PySide6.QtCore import QObject, QThread, Signal

__all__ = ["ReadWorker", "start_read"]


def _gb(n: int) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e8 else f"{n / 1e6:.1f} MB"


class _Cancelled(Exception):
    pass


class ReadWorker(QObject):
    """Runs ``read(progress)`` once; set ``stop`` to cancel between two slices.

    ``progress(done, total)``, or ``progress(done, total, text)`` to say also what is being
    done (``message``); ``total`` 0: how far is not known."""

    progressed = Signal(int, int)
    message = Signal(str)
    done = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, read: Callable[..., np.ndarray], nbytes: int, memory_hint: str = ""):
        super().__init__()
        self.read = read
        self.nbytes = nbytes
        self.memory_hint = memory_hint
        self.stop = False

    def _progress(self, done: int, total: int, text: str = "") -> None:
        if self.stop:
            raise _Cancelled
        self.progressed.emit(done, total)
        if text:
            self.message.emit(text)

    def run(self) -> None:
        try:
            volume = self.read(progress=self._progress)
        except _Cancelled:
            self.cancelled.emit()
        except MemoryError:
            message = "Not enough memory"
            if self.nbytes:
                message += f" (about {_gb(self.nbytes)} needed)"
            self.failed.emit(f"{message}. {self.memory_hint}".strip())
        except Exception as exc:  # report any reading error to the user
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.done.emit(volume)
        finally:
            # end the worker's event loop from inside it: a quit() queued to the main
            # thread would arrive only after the main thread has started waiting.
            # Never quit the main thread (run() called directly): Qt would leave it
            # flagged to quit, and every later local event loop would return at once.
            if not QThread.isMainThread():
                QThread.currentThread().quit()


def start_read(
    parent: QObject, read: Callable[..., np.ndarray], nbytes: int, memory_hint: str = ""
) -> tuple[QThread, ReadWorker]:
    """A thread that will run ``read`` when started.

    Connect to the worker's signals, then ``thread.start()``; call ``thread.wait()``
    after one of done, failed or cancelled has arrived.
    """
    thread = QThread(parent)
    worker = ReadWorker(read, nbytes, memory_hint)
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    return thread, worker
