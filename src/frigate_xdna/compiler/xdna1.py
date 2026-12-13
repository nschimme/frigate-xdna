"""XDNA1 (Ryzen AI Phoenix / Hawk Point, AIE2) compiler backend.

bf16 with fp32 accumulation, one xclbin per model plan, one instruction stream
per NPU segment.

Same lifecycle interface as the vendor job (RealCompileJob): the JobManager
drives it with poll(); the multi-second subprocess runs on a worker thread.
The subprocess is backends/xdna1/compile_model.py running under the AIE toolchain
interpreter; it never touches the NPU, so compiling while another model serves
is safe.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field

from ..config import DEFAULT_DEVICE
from ..errors import INVALID_ARGS, NOT_READY, FxdnaError
from ..observability.host_info import npu_pci_id

BACKEND_ID = "xdna1-bf16-v1"
RECIPE_ID = "xdna1-bf16-v1"
TARGET_PROFILE = "xdna1-aie2-phoenix-npu1-4col"
ARTIFACT_COMPAT_ID = "xdna1-artifact-v2"
# mlir-aie device name -> (target profile, artifact compat id). Both are hashed into the
# compile key, so the two generations never share a cached artifact.
TARGETS = {
    "npu": (TARGET_PROFILE, ARTIFACT_COMPAT_ID),
    "npu2": ("xdna2-aie2p-npu2-4col", "xdna2-artifact-v2"),
}
PCI_XDNA1 = "1022:1502"
PCI_XDNA2 = "1022:17f0"
TARGET_ENV = "FXDNA_XDNA1_TARGET"
UNSUPPORTED_MARKER = "UNSUPPORTED_MODEL:"  # printed by compile_model.py
_PKG = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "backends", "xdna1"))
# Directory containing the `frigate_xdna` package: the compile child imports
# the planner/generator through it (python -m), it is not run by file path.
_SRC_ROOT = os.path.abspath(os.path.join(_PKG, "..", "..", ".."))


def child_env_pythonpath() -> dict:
    """PYTHONPATH entry that makes `frigate_xdna` importable in a child
    interpreter, or {}.

    PYTHONPATH outranks the child's own site-packages, so it is only set
    when the package's parent holds nothing but `frigate_xdna` (a checkout's
    src/). In a shared site-packages it would shadow the toolchain/worker
    environment's numpy/onnx; there `frigate_xdna` must be installed in the
    child environment instead.
    """
    try:
        names = {n for n in os.listdir(_SRC_ROOT)
                 if n != "__pycache__" and not n.endswith(".egg-info")}
    except OSError:
        return {}
    return {"PYTHONPATH": _SRC_ROOT} if names == {"frigate_xdna"} else {}
_COMPILE_MODULE = "frigate_xdna.backends.xdna1.compile_model"


def _jobs(raw) -> int:
    try:
        n = int(raw or 4)
    except ValueError:
        n = 0
    if n < 1:
        raise FxdnaError(INVALID_ARGS, "INVALID_CONFIG",
                         f"FXDNA_XDNA1_JOBS must be a positive integer, got {raw!r}")
    return n


def detect_target(env, sys_root: str = "/sys") -> str:
    """mlir-aie device to build for. FXDNA_XDNA1_TARGET wins; otherwise the PCI id of
    the NPU decides. XDNA2 has to be asked for: its build has never run on hardware.
    No visible NPU (offline compile, tests) builds for XDNA1."""
    wanted = env.get(TARGET_ENV)
    if wanted:
        if wanted not in TARGETS:
            raise FxdnaError(INVALID_ARGS, "INVALID_CONFIG",
                             f"{TARGET_ENV} must be 'npu' or 'npu2', got {wanted!r}")
        return wanted
    device = os.path.basename((env.get("FXDNA_DEVICE") or "").strip() or DEFAULT_DEVICE)
    pci = npu_pci_id(sys_root, device)
    if pci in (None, PCI_XDNA1):
        return "npu"
    hint = (f"XDNA2 support is experimental and has never run on hardware; set "
            f"{TARGET_ENV}=npu2 to try it") if pci == PCI_XDNA2 else \
        "this backend supports AMD XDNA1 (and, experimentally, XDNA2)"
    raise FxdnaError(NOT_READY, "NOT_READY", f"NPU {pci}: {hint}")


@dataclass
class Xdna1Config:
    tools_dir: str
    python: str  # interpreter with the AIE toolchain (mlir-aie, llvm-aie, onnx)
    jobs: int = 4
    lib_dirs: tuple = ("/usr/lib/x86_64-linux-gnu",)
    xrt_root: str = "/usr"
    target: str = "npu"  # key of TARGETS
    _identity: dict = field(default_factory=dict, repr=False)

    @classmethod
    def from_env(cls, env=None, sys_root: str = "/sys") -> Xdna1Config:
        env = os.environ if env is None else env
        tools = env.get("FXDNA_XDNA1_TOOLS") or _PKG
        libs = tuple(
            p
            for p in (env.get("FXDNA_XDNA1_LIBS") or "/usr/lib/x86_64-linux-gnu").split(
                ":"
            )
            if p
        )
        return cls(
            tools_dir=tools,
            python=env.get("FXDNA_XDNA1_PYTHON") or sys.executable,
            jobs=_jobs(env.get("FXDNA_XDNA1_JOBS")),
            lib_dirs=libs,
            xrt_root=env.get("FXDNA_XDNA1_XRT_ROOT") or "/usr",
            target=detect_target(env, sys_root),
        )

    @property
    def target_profile(self) -> str:
        return TARGETS[self.target][0]

    @property
    def worker_bin(self) -> str:
        return os.path.join(self.tools_dir, "fxdna-worker-xdna1")

    def compile_argv(self) -> list:
        """Interpreter + entry point of the compile child. An explicit
        FXDNA_XDNA1_TOOLS directory holding its own compile_model.py wins
        (dev/test override); otherwise the packaged module runs via -m."""
        script = os.path.join(self.tools_dir, "compile_model.py")
        if self.tools_dir != _PKG and os.path.isfile(script):
            return [self.python, script]
        return [self.python, "-m", _COMPILE_MODULE]

    def identity(self) -> dict:
        """Cache identity (recipe / payload hashes, target, compat id).

        Computed once by the toolchain interpreter.
        """
        if not self._identity:
            try:
                r = subprocess.run(
                    [*self.compile_argv(), "--identity"],
                    capture_output=True,
                    text=True,
                    timeout=120,
                    env=dict(os.environ, **child_env_pythonpath()),
                )
                if r.returncode != 0:
                    raise ValueError(r.stderr[-300:])
                ident = json.loads(r.stdout.strip().splitlines()[-1])
                for key in ("recipe_config_sha256", "payload_sha256"):
                    ident[key]  # KeyError when the toolchain output is malformed
            except (OSError, subprocess.SubprocessError, ValueError, KeyError,
                    IndexError) as e:
                raise FxdnaError(
                    NOT_READY, "NOT_READY",
                    f"xdna1 toolchain unavailable (identity failed: "
                    f"{type(e).__name__}: {str(e)[:300]}); check FXDNA_XDNA1_PYTHON",
                ) from e
            self._identity = {
                "recipe_id": RECIPE_ID,
                "recipe_cfg": ident["recipe_config_sha256"],
                "payload": ident["payload_sha256"],
                "target": self.target_profile,
                "compat": TARGETS[self.target][1],
            }
        return dict(self._identity)


@dataclass
class CompileResult:
    returncode: int
    error: str = ""
    rai_path: str = ""
    wall_s: float = 0.0
    peak_rss_kb: int = 0
    vm_peak_kb: int = 0
    bf16_sha256: str = ""
    probe: str = (
        ""  # no device is used while compiling, so there is never an in-compile probe
    )
    detail: str = ""


# One compile tree at a time per process: each runs `jobs` parallel mlir-aie builds
# (about 2 GiB RSS) and the disk preflight sizes a single tree, so a second job
# waits (shown as PREPARING) instead of doubling the peak.
_COMPILE_SLOT = threading.Semaphore(1)


class Xdna1CompileJob:
    TERMINAL = (
        "PREPARED",
        "COMPILE_FAILED",
        "UNSUPPORTED_CONTRACT",
        "RESOURCE_EXCEEDED",
        "VALIDATION_FAILED",
        "INTERRUPTED",
    )
    BACKEND_ID = BACKEND_ID

    def __init__(
        self,
        source_sha256: str,
        compile_key: str,
        source_path: str,
        workdir: str,
        config: Xdna1Config,
        timeout_s: float = 2700.0,
        data_dir: str | None = None,
        **ignored,
    ):
        self.source_sha256, self.compile_key = source_sha256, compile_key
        self._source_path, self._workdir, self._cfg, self._timeout_s = (
            source_path,
            workdir,
            config,
            timeout_s,
        )
        self.state, self.elapsed_s = "QUEUED", 0.0
        self.result: CompileResult | None = None
        self.log: list[str] = []
        self._phase = "COMPILING"
        self._thread: threading.Thread | None = None
        self._t0 = 0.0

    @property
    def phase(self) -> str:
        return self._phase if self.state == "COMPILING" else self.state

    def _run(self):
        self._phase = "PREPARING"  # waiting for the compile slot looks like preparing
        with _COMPILE_SLOT:
            self._run_locked()

    def _run_locked(self):
        os.makedirs(self._workdir, exist_ok=True)
        out = os.path.join(self._workdir, "model.rai")
        t0 = time.monotonic()
        cmd = [
            *self._cfg.compile_argv(),
            self._source_path,
            os.path.join(self._workdir, "build"),
            out,
            str(self._cfg.jobs),
            self._cfg.target,
        ]
        env = {
            "PATH": os.path.dirname(self._cfg.python) + ":/usr/bin:/bin",
            "HOME": self._workdir,
            "TMPDIR": self._workdir,
            "PYTHONHASHSEED": "0",
            **child_env_pythonpath(),
            "VIRTUAL_ENV": os.path.dirname(os.path.dirname(self._cfg.python)),
        }
        tail, done = [], {}
        try:
            p = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
                cwd=self._workdir,
                start_new_session=True,
            )
            timer = threading.Timer(self._timeout_s, lambda: os.killpg(p.pid, 9))
            timer.start()
            try:
                for line in p.stdout:
                    tail.append(line.rstrip())
                    tail[:] = tail[-20:]
                    try:
                        msg = json.loads(line)
                    except ValueError:
                        continue
                    if msg.get("phase") == "DONE":
                        done = msg
                    elif msg.get("phase"):
                        self._phase = {
                            "PLANNING": "PREPARING",
                            "PLANNED": "PREPARING",
                            "STREAM": "COMPILING",
                            "PACKING": "VALIDATING",
                        }.get(msg["phase"], "COMPILING")
                rc = p.wait()
            finally:
                timer.cancel()
                p.stdout.close()
        except OSError as e:
            self.result = CompileResult(
                1, error=f"cannot start compiler: {e}", wall_s=time.monotonic() - t0
            )
            return
        timed_out = rc in (-9, 137) and time.monotonic() - t0 >= self._timeout_s
        detail = json.dumps(done)
        if rc != 0:
            # the operator-facing reason: the planner's own message when it
            # rejected the graph, else the last lines of compiler output
            marked = [x for x in tail if x.startswith(UNSUPPORTED_MARKER)]
            detail = (marked[-1] if marked else " | ".join(tail[-3:]))[:400]
        self.result = CompileResult(
            124 if timed_out else rc,
            error="" if rc == 0 else " | ".join(tail[-3:])[:400],
            rai_path=out if rc == 0 and os.path.isfile(out) else "",
            wall_s=time.monotonic() - t0,
            bf16_sha256=done.get("source_sha256", ""),
            detail=detail,
        )

    def poll(self, dt_s: float) -> str:
        if self.state in self.TERMINAL:
            return self.state
        if self._thread is None:
            self._t0 = time.monotonic()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
            self.state = "COMPILING"
            self.log.append("compiling")
            return self.state
        self.elapsed_s = time.monotonic() - self._t0
        if self._thread.is_alive():
            return self.state
        r = self.result
        if r is None or r.returncode == 124:
            self.state = "COMPILE_FAILED"
            self.log.append("failed:timeout-or-crash")
        elif r.detail.startswith(UNSUPPORTED_MARKER):
            self.state = "UNSUPPORTED_CONTRACT"
            self.log.append(f"unsupported:{r.detail}")
        elif r.returncode != 0 or not r.rai_path:
            self.state = "COMPILE_FAILED"
            self.log.append(f"failed:rc={r.returncode}:{r.error}")
        else:
            self.state = "PREPARED"
            self.log.append("prepared")
        return self.state
