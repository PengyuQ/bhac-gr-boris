"""Equatorial monoenergetic injection on a full-azimuth postradE grid."""

import json
from pathlib import Path

import numpy as np

from .gr_boris_cuda import GridMetadata


def sample_ring(grid_dir, radius, count, gamma_prime, *, seed=None):
    """Return (x, u_i) ready for StaticGRBorisCUDA; gamma_prime is E'/(m c²).

    Position and comoving direction use separate random streams. The input
    grid must cover the full azimuth, with r0 = hslope = 0 as in postrad.py.
    """
    root = Path(grid_dir)
    info = json.loads((root / "grid_meta.json").read_text())
    grid = GridMetadata.from_mapping(info)
    if grid.r0 or grid.hslope or len(grid.nx) != 3 or min(grid.nx) < 2:
        raise ValueError("Expected a uniform 3D grid with r0 = hslope = 0")
    if not np.isfinite(radius) or radius <= 0 or not np.isfinite(gamma_prime) or gamma_prime < 1:
        raise ValueError("Expected positive radius and finite gamma_prime >= 1")
    if not isinstance(count, (int, np.integer)) or count <= 0:
        raise ValueError("count must be a positive integer")
    lo = np.asarray(grid.minimum)
    dx = (np.asarray(grid.maximum) - lo) / (np.asarray(grid.nx) - 1)
    if not np.all(dx > 0) or not np.isclose(dx[2]*grid.nx[2], 2*np.pi, rtol=1e-6):
        raise ValueError("Expected increasing axes and full periodic azimuth")

    pos_seed, dir_seed = np.random.SeedSequence(seed).spawn(2)
    x = np.empty((count, 3))
    x[:, :2] = (np.log(radius), np.pi/2)
    x[:, 2] = np.random.default_rng(pos_seed).uniform(0., 2*np.pi, count)
    directions = np.random.default_rng(dir_seed)
    mu = directions.uniform(-1., 1., count)
    psi = directions.uniform(0., 2*np.pi, count)
    rho = np.sqrt(1. - mu**2)
    n = np.column_stack((rho*np.cos(psi), rho*np.sin(psi), mu))
    p = np.sqrt((gamma_prime - 1.)*(gamma_prime + 1.))*n

    # At fixed r and theta, bilinear interpolation leaves a 1D periodic ring.
    ij = (x[0, :2] - lo[:2]) / dx[:2]
    last = np.asarray(grid.nx[:2]) - 1
    if not np.all((0 <= ij) & (ij <= last)):
        raise ValueError("Ring outside grid centers")
    i, j = np.minimum(np.floor(ij).astype(int), last - 1)
    a, b = ij - [i, j]
    kf = (x[:, 2] - lo[2]) / dx[2]
    k = np.floor(kf).astype(int)
    w = kf - k
    fluid = np.empty_like(x)
    for col, field in enumerate(("u1", "u2", "u3")):
        data = np.load(root / info["fields"][field], mmap_mode="r", allow_pickle=False)
        if data.shape != grid.nx:
            raise ValueError(f"Incorrect field shape for {field}")
        v = data[i:i+2, j:j+2, :].astype(float)
        ring = (1-b)*((1-a)*v[0, 0]+a*v[1, 0]) + b*((1-a)*v[0, 1]+a*v[1, 1])
        fluid[:, col] = (1-w)*ring[k % len(ring)] + w*ring[(k+1) % len(ring)]
    if not np.isfinite(fluid).all():
        raise ValueError("Nonfinite fluid four-velocity on injection ring")

    # Equatorial Cholesky factor of the spatial metric in (ln r, theta, phi).
    # It maps orthonormal FIDO components to covariant spatial components.
    s = np.sqrt(1. + 2./radius)
    L = np.array([[radius*s, 0., 0.], [0., radius, 0.], [-grid.spin*s, 0., radius]])
    U = np.linalg.solve(L, fluid.T).T
    gamma_f = np.sqrt(1. + np.sum(U*U, axis=1))
    # Boost by the fluid velocity, expressed using U = gamma_f * v_f.
    boost = gamma_prime + np.sum(p*U, axis=1)/(gamma_f + 1.)
    return x, (p + boost[:, None]*U) @ L.T
