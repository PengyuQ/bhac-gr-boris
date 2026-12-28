"""Fused CuPy/CUDA backend for the corrected static Kerr-MKS GR-Boris pusher."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import numpy as np


STATUS_ACTIVE = 0
STATUS_CAPTURED = 1
STATUS_ESCAPED = 2
STATUS_FAILED = 3


def _cupy():
    try:
        import cupy as cp
    except ImportError as exc:  # pragma: no cover - exercised on CPU-only installations
        raise RuntimeError(
            "Install CuPy for your CUDA version (see README.md)."
        ) from exc
    return cp


@dataclass(frozen=True)
class GridMetadata:
    nx: tuple[int, int, int]
    minimum: tuple[float, float, float]
    maximum: tuple[float, float, float]
    spin: float
    r0: float
    hslope: float

    @classmethod
    def from_mapping(cls, meta: Dict[str, Any]) -> "GridMetadata":
        if str(meta.get("coord", "")).lower() != "mks":
            raise ValueError("The CUDA reference backend currently supports Kerr MKS only")
        if not meta.get("u_is_covariant", False) or not meta.get("b_is_contravariant", False):
            raise ValueError("Expected covariant fluid u_i and contravariant B^i")
        return cls(
            nx=tuple(int(v) for v in meta["nx"]),
            minimum=(float(meta["x1_min"]), float(meta["x2_min"]), float(meta["x3_min"])),
            maximum=(float(meta["x1_max"]), float(meta["x2_max"]), float(meta["x3_max"])),
            spin=float(meta.get("a", 0.9375)),
            r0=float(meta.get("r0", 0.0)),
            hslope=float(meta.get("hslope", 0.0)),
        )


class StaticGRBorisCUDA:
    """Own static fields and particle state on one CUDA device."""

    def __init__(
        self,
        grid_dir: str | Path,
        x0: np.ndarray,
        u0: np.ndarray,
        *,
        device: int = 0,
        force_scale: float = 1.0,
        r_cut: float = 0.0,
        r_escape: float = 0.0,
        tolerance: float = 1.0e-8,
        max_iterations: int = 50,
        block_size: int = 128,
        max_registers: int = 0,
        energy_ledger: bool = False,
    ) -> None:
        cp = _cupy()
        self.cp = cp
        self.device = int(device)
        self.force_scale = float(force_scale)
        self.r_cut = float(r_cut)
        self.r_escape = float(r_escape)
        self.tolerance = float(tolerance)
        self.max_iterations = int(max_iterations)
        self.block_size = int(block_size)
        self.max_registers = int(max_registers)
        self.energy_ledger = bool(energy_ledger)
        if self.block_size <= 0 or self.block_size > 1024:
            raise ValueError("block_size must be between 1 and 1024")

        x0 = np.asarray(x0, dtype=np.float64)
        u0 = np.asarray(u0, dtype=np.float64)
        if x0.ndim != 2 or x0.shape[1] != 3 or u0.shape != x0.shape:
            raise ValueError("x0 and u0 must both have shape (npart, 3)")
        if not np.isfinite(x0).all() or not np.isfinite(u0).all():
            raise ValueError("Initial particle state must be finite")

        grid_path = Path(grid_dir)
        meta = json.loads((grid_path / "grid_meta.json").read_text(encoding="utf-8"))
        self.meta = GridMetadata.from_mapping(meta)
        if len(self.meta.nx) != 3 or min(self.meta.nx) < 2 or any(
            not np.isfinite(hi - lo) or hi <= lo
            for lo, hi in zip(self.meta.minimum, self.meta.maximum)
        ):
            raise ValueError("Expected three increasing grid axes with at least two cells each")
        source_path = Path(__file__).with_name("gr_boris_static.cu")
        source = source_path.read_text(encoding="utf-8")

        with cp.cuda.Device(self.device):
            compile_options = ["--std=c++11"]
            if self.max_registers > 0:
                compile_options.append(f"--maxrregcount={self.max_registers}")
            if self.energy_ledger:
                compile_options.append("-DTRACER_DIAGNOSTICS=1")
            self.module = cp.RawModule(
                code=source,
                options=tuple(compile_options),
                name_expressions=("advance_static_gr_boris",),
            )
            self.kernel = self.module.get_function("advance_static_gr_boris")
            fields = meta["fields"]
            def load_field(name):
                field = np.load(grid_path / fields[name], mmap_mode="r", allow_pickle=False)
                if field.shape != self.meta.nx or not np.isfinite(field).all():
                    raise ValueError(f"Invalid shape or nonfinite values in field {name}")
                return cp.asarray(field, dtype=cp.float32, order="C")

            self.fields = tuple(load_field(name) for name in ("u1", "u2", "u3", "b1", "b2", "b3"))
            self.x = cp.asarray(np.ascontiguousarray(x0))
            self.u = cp.asarray(np.ascontiguousarray(u0))
            self.status = cp.zeros(x0.shape[0], dtype=cp.int8)
            self.termination_time = cp.full(x0.shape[0], cp.nan, dtype=cp.float64)
            self.termination_x = cp.full_like(self.x, cp.nan)
            self.termination_u = cp.full_like(self.u, cp.nan)
            self.max_iter_u = cp.zeros(x0.shape[0], dtype=cp.int32)
            self.max_iter_x = cp.zeros(x0.shape[0], dtype=cp.int32)
            self.accepted_steps = cp.zeros(x0.shape[0], dtype=cp.int64)
            self.max_omega_dt = cp.zeros(x0.shape[0], dtype=cp.float64)
            self.max_cell_fraction = cp.zeros(x0.shape[0], dtype=cp.float64)
            if self.energy_ledger:
                self.diag_initial_einf = cp.full(x0.shape[0], cp.nan, dtype=cp.float64)
                self.diag_final_einf = cp.full(x0.shape[0], cp.nan, dtype=cp.float64)
                self.diag_em_work = cp.zeros(x0.shape[0], dtype=cp.float64)
                self.diag_geometry_work = cp.zeros(x0.shape[0], dtype=cp.float64)
                self.diag_positive_em_work = cp.zeros(x0.shape[0], dtype=cp.float64)
                self.diag_negative_em_work = cp.zeros(x0.shape[0], dtype=cp.float64)
            cp.cuda.runtime.deviceSynchronize()
        self.npart = int(x0.shape[0])
        self.current_step = 0
        self.kernel_seconds = 0.0
        self.requested_particle_steps = 0

    @property
    def memory_bytes(self) -> int:
        arrays = [*self.fields, self.x, self.u, self.status, self.termination_time,
                  self.termination_x, self.termination_u, self.max_iter_u, self.max_iter_x,
                  self.accepted_steps, self.max_omega_dt, self.max_cell_fraction]
        if self.energy_ledger:
            arrays.extend((self.diag_initial_einf, self.diag_final_einf,
                           self.diag_em_work, self.diag_geometry_work,
                           self.diag_positive_em_work, self.diag_negative_em_work))
        return int(sum(array.nbytes for array in arrays))

    def advance(self, nsteps: int, dt: float) -> float:
        """Advance ``nsteps`` in one fused launch and return kernel wall seconds."""
        cp = self.cp
        nsteps = int(nsteps)
        if nsteps <= 0:
            return 0.0
        if not dt > 0.0:
            raise ValueError("dt must be positive")
        nx, ny, nz = self.meta.nx
        minimum = self.meta.minimum
        maximum = self.meta.maximum
        blocks = (self.npart + self.block_size - 1) // self.block_size
        args = (
            self.x,
            self.u,
            self.status,
            self.termination_time,
            self.termination_x,
            self.termination_u,
            self.max_iter_u,
            self.max_iter_x,
            self.accepted_steps,
            self.max_omega_dt,
            self.max_cell_fraction,
        )
        if self.energy_ledger:
            args += (
                self.diag_initial_einf,
                self.diag_final_einf,
                self.diag_em_work,
                self.diag_geometry_work,
                self.diag_positive_em_work,
                self.diag_negative_em_work,
            )
        args += (
            *self.fields,
            np.int32(self.npart),
            np.int32(nsteps),
            np.int64(self.current_step),
            np.float64(dt),
            np.float64(self.force_scale),
            np.float64(self.meta.spin),
            np.float64(self.meta.r0),
            np.float64(self.meta.hslope),
            np.int32(nx),
            np.int32(ny),
            np.int32(nz),
            np.float64(minimum[0]),
            np.float64(maximum[0]),
            np.float64(minimum[1]),
            np.float64(maximum[1]),
            np.float64(minimum[2]),
            np.float64(maximum[2]),
            np.float64(self.r_cut),
            np.float64(self.r_escape),
            np.float64(self.tolerance),
            np.int32(self.max_iterations),
        )
        with cp.cuda.Device(self.device):
            start = cp.cuda.Event()
            stop = cp.cuda.Event()
            start.record()
            self.kernel((blocks,), (self.block_size,), args)
            stop.record()
            stop.synchronize()
            elapsed = float(cp.cuda.get_elapsed_time(start, stop)) * 1.0e-3
        self.current_step += nsteps
        self.kernel_seconds += elapsed
        self.requested_particle_steps += nsteps * self.npart
        return elapsed

    def state(self) -> Dict[str, np.ndarray]:
        cp = self.cp
        with cp.cuda.Device(self.device):
            state = {
                "x": cp.asnumpy(self.x),
                "u": cp.asnumpy(self.u),
                "status": cp.asnumpy(self.status),
                "termination_time": cp.asnumpy(self.termination_time),
                "termination_x": cp.asnumpy(self.termination_x),
                "termination_u": cp.asnumpy(self.termination_u),
                "max_iter_u": cp.asnumpy(self.max_iter_u),
                "max_iter_x": cp.asnumpy(self.max_iter_x),
                "accepted_steps": cp.asnumpy(self.accepted_steps),
                "max_omega_dt": cp.asnumpy(self.max_omega_dt),
                "max_cell_fraction": cp.asnumpy(self.max_cell_fraction),
            }
            if self.energy_ledger:
                state.update({
                    "diag_initial_einf": cp.asnumpy(self.diag_initial_einf),
                    "diag_final_einf": cp.asnumpy(self.diag_final_einf),
                    "diag_em_work": cp.asnumpy(self.diag_em_work),
                    "diag_geometry_work": cp.asnumpy(self.diag_geometry_work),
                    "diag_positive_em_work": cp.asnumpy(self.diag_positive_em_work),
                    "diag_negative_em_work": cp.asnumpy(self.diag_negative_em_work),
                })
            return state

    def restore_state(self, state: Dict[str, np.ndarray], *, current_step: int) -> None:
        """Restore a production checkpoint at its absolute integration step."""
        cp = self.cp
        current_step = int(current_step)
        if current_step < 0:
            raise ValueError("current_step must be non-negative")
        required = (
            "x", "u", "status", "termination_time", "termination_x", "termination_u",
            "accepted_steps", "max_omega_dt", "max_cell_fraction",
        )
        missing = [name for name in required if name not in state]
        if missing:
            raise KeyError(f"checkpoint is missing arrays: {missing}")
        vector_shape = (self.npart,)
        state_shape = (self.npart, 3)
        shapes = {
            "x": state_shape, "u": state_shape,
            "termination_x": state_shape, "termination_u": state_shape,
            "status": vector_shape, "termination_time": vector_shape,
            "accepted_steps": vector_shape, "max_omega_dt": vector_shape,
            "max_cell_fraction": vector_shape,
        }
        for name, expected in shapes.items():
            actual = np.asarray(state[name]).shape
            if actual != expected:
                raise ValueError(f"checkpoint {name} shape {actual} != {expected}")
        if not np.isfinite(np.asarray(state["x"])).all() or not np.isfinite(np.asarray(state["u"])).all():
            raise ValueError("checkpoint x/u must be finite, including terminal particles")
        status = np.asarray(state["status"], dtype=np.int8)
        if np.any((status < STATUS_ACTIVE) | (status > STATUS_FAILED)):
            raise ValueError("checkpoint contains an unknown particle status")
        with cp.cuda.Device(self.device):
            self.x[...] = cp.asarray(np.asarray(state["x"], dtype=np.float64))
            self.u[...] = cp.asarray(np.asarray(state["u"], dtype=np.float64))
            self.status[...] = cp.asarray(status)
            self.termination_time[...] = cp.asarray(np.asarray(state["termination_time"], dtype=np.float64))
            self.termination_x[...] = cp.asarray(np.asarray(state["termination_x"], dtype=np.float64))
            self.termination_u[...] = cp.asarray(np.asarray(state["termination_u"], dtype=np.float64))
            self.accepted_steps[...] = cp.asarray(np.asarray(state["accepted_steps"], dtype=np.int64))
            self.max_omega_dt[...] = cp.asarray(np.asarray(state["max_omega_dt"], dtype=np.float64))
            self.max_cell_fraction[...] = cp.asarray(np.asarray(state["max_cell_fraction"], dtype=np.float64))
            if self.energy_ledger:
                for name in (
                    "diag_initial_einf", "diag_final_einf", "diag_em_work",
                    "diag_geometry_work", "diag_positive_em_work",
                    "diag_negative_em_work",
                ):
                    target = getattr(self, name)
                    if name in state:
                        target[...] = cp.asarray(np.asarray(state[name], dtype=np.float64))
                    elif name in ("diag_initial_einf", "diag_final_einf"):
                        target.fill(cp.nan)
                    else:
                        target.fill(0.0)
            self.max_iter_u.fill(0)
            self.max_iter_x.fill(0)
            cp.cuda.runtime.deviceSynchronize()
        self.current_step = current_step
        self.kernel_seconds = 0.0
        self.requested_particle_steps = 0

    def benchmark(self, nsteps: int, dt: float, repeats: int = 3) -> Dict[str, float]:
        """Measure fused-kernel throughput without counting compile or field upload."""
        cp = self.cp
        original = self.state()
        timings = []
        self.advance(1, dt)  # JIT and cache warm-up
        for _ in range(int(repeats)):
            with cp.cuda.Device(self.device):
                self.x[...] = cp.asarray(original["x"])
                self.u[...] = cp.asarray(original["u"])
                self.status[...] = cp.asarray(original["status"])
                self.termination_time.fill(cp.nan)
                self.termination_x.fill(cp.nan)
                self.termination_u.fill(cp.nan)
                self.max_iter_u.fill(0)
                self.max_iter_x.fill(0)
                self.accepted_steps.fill(0)
                self.max_omega_dt.fill(0.0)
                self.max_cell_fraction.fill(0.0)
                if self.energy_ledger:
                    self.diag_initial_einf.fill(cp.nan)
                    self.diag_final_einf.fill(cp.nan)
                    self.diag_em_work.fill(0.0)
                    self.diag_geometry_work.fill(0.0)
                    self.diag_positive_em_work.fill(0.0)
                    self.diag_negative_em_work.fill(0.0)
                cp.cuda.runtime.deviceSynchronize()
            timings.append(self.advance(nsteps, dt))
        median = float(np.median(timings))
        state = self.state()
        accepted = int(np.sum(state["accepted_steps"]))
        return {
            "particles": self.npart,
            "steps": int(nsteps),
            "median_kernel_seconds": median,
            "requested_particle_steps_per_second": self.npart * int(nsteps) / median,
            "accepted_particle_steps": accepted,
            "accepted_particle_steps_per_second": accepted / median,
            "status_counts": {
                str(int(value)): int(count)
                for value, count in zip(*np.unique(state["status"], return_counts=True))
            },
            "max_omega_dt": float(np.max(state["max_omega_dt"])),
            "max_cell_fraction": float(np.max(state["max_cell_fraction"])),
            "max_registers_requested": self.max_registers,
            "kernel_registers": int(self.kernel.attributes["num_regs"]),
            "kernel_local_memory_bytes": int(self.kernel.attributes["local_size_bytes"]),
            "device_memory_bytes": self.memory_bytes,
        }
