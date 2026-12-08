"""Vendor (VAIML / FlexMLRT) backend adapter. Real and fake compile jobs
stay in the supervisor's factory (they depend on its prefixes)."""
from __future__ import annotations

from ..runtime import native as _native


class VendorBackend:
    single_context = False

    def __init__(self, backend_id: str, identity: dict):
        self.backend_id = backend_id
        self._identity = identity
        self.worker_bin = _native.worker_binary()

    def identity(self) -> dict:
        return dict(self._identity)

    def make_compile_job(self, supervisor, **kw):
        return None

    def spawn_worker(self, worker_bin: str):
        return _native.NativeWorker.spawn(worker_bin,
                                          _native.worker_lib_dirs())
