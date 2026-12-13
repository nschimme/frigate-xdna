"""XDNA1 (Phoenix / Hawk Point) bf16 backend adapter."""
from __future__ import annotations

import os

from ...compiler import xdna1 as _x
from ...runtime import native as _native


class Xdna1Backend:
    backend_id = _x.BACKEND_ID
    single_context = True

    def __init__(self, config=None):
        self.config = config or _x.Xdna1Config.from_env()
        self.worker_bin = self.config.worker_bin

    def identity(self) -> dict:
        return self.config.identity()

    def make_compile_job(self, supervisor, **kw):
        if not kw.get("compile_key"):
            return None
        source_path = kw.get("source_path", "") or \
            supervisor._compile_source_path(kw.get("source_sha256") or "")
        return _x.Xdna1CompileJob(
            source_sha256=kw.get("source_sha256", ""),
            compile_key=kw.get("compile_key", ""),
            source_path=source_path,
            workdir=os.path.join(supervisor.data_dir, "work",
                                 kw.get("job_uuid", "nojobs")),
            config=self.config, timeout_s=supervisor.compiler_timeout_s,
            data_dir=supervisor.data_dir)

    def spawn_worker(self, worker_bin: str):
        return _native.NativeWorker.spawn(
            worker_bin, list(self.config.lib_dirs),
            xrt_root=self.config.xrt_root, use_shm=True)
