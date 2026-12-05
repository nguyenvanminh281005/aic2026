"""GPU models that load on first use and give their memory back after sitting idle."""

import gc
import threading
import time
from contextlib import contextmanager

from loguru import logger

_registry: list["LazyModel"] = []


class LazyModel:
    """Subclasses implement `_load` and `_unload`; callers wrap GPU work in `with model.using():`.

    The lock also serializes GPU work: requests run on several threads but must take turns.
    """

    name = "model"

    def __init__(self):
        self._lock = threading.RLock()
        self._last_used = time.monotonic()
        self.loads = 0
        _registry.append(self)

    @property
    def loaded(self) -> bool:
        raise NotImplementedError

    def _load(self) -> None:
        raise NotImplementedError

    def _unload(self) -> None:
        raise NotImplementedError

    @contextmanager
    def using(self):
        with self._lock:
            if not self.loaded:
                started = time.perf_counter()
                self._load()
                self.loads += 1
                logger.info(f"{self.name} loaded in {time.perf_counter() - started:.1f}s")
            try:
                yield
            finally:
                self._last_used = time.monotonic()

    def load(self) -> None:
        with self.using():
            pass

    def unload_if_idle(self, idle_seconds: float) -> bool:
        with self._lock:
            if not self.loaded or time.monotonic() - self._last_used < idle_seconds:
                return False
            self._unload()
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
            logger.info(f"{self.name} unloaded after {idle_seconds / 60:g} idle minutes")
            return True


def model_status() -> dict[str, bool]:
    return {model.name: model.loaded for model in _registry}


def model_details() -> dict[str, dict]:
    """Per model: whether it is on the GPU, seconds since its last request, and how many times it was loaded."""
    now = time.monotonic()
    return {
        model.name: {"loaded": model.loaded, "idle_s": round(now - model._last_used), "loads": model.loads}
        for model in _registry
    }


class IdleUnloader:
    """Background thread that unloads every registered model once it has been idle long enough."""

    def __init__(self, idle_seconds: float, check_every: float = 30.0):
        self.idle_seconds = idle_seconds
        self.check_every = min(check_every, idle_seconds)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self.idle_seconds <= 0:
            return
        self._thread = threading.Thread(target=self._run, name="idle-unloader", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def _run(self) -> None:
        while not self._stop.wait(self.check_every):
            for model in list(_registry):
                try:
                    model.unload_if_idle(self.idle_seconds)
                except Exception as exc:
                    logger.error(f"Unloading {model.name} failed: {exc}")
