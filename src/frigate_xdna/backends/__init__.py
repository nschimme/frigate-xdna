"""Backend seam: the few places where the XDNA1 (open mlir-aie) and the
vendor (VAIML/FlexMLRT) backends differ. Import-light on purpose: the
compile and worker environments import this package."""
from __future__ import annotations

from typing import Protocol


class Backend(Protocol):
    backend_id: str
    #: One NPU context at a time: retire the old worker before spawning the
    #: new one, and re-activating the live key is a no-op.
    single_context: bool
    worker_bin: str

    def identity(self) -> dict: ...

    def make_compile_job(self, supervisor, **kw):
        """Return a compile job, or None to fall through to the
        supervisor's remaining (real/fake) job factories."""

    def spawn_worker(self, worker_bin: str): ...
