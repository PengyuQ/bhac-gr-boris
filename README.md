# bhac-gr-boris

A CUDA test-particle integrator for a frozen, uniform modified Kerr–Schild
(MKS) grid exported from BHAC. This package provides the pusher, a
reader for one postradE format, and an optional equatorial ring sampler.
BHAC itself and simulation snapshots are not included.

## Method and version

One coordinate-time step consists of a half position update, two relativistic
Boris half-steps bracketing an implicit midpoint geodesic momentum update,
and a final half position update. The kernel interpolates the fields at the
position midpoint and reconstructs the ideal-MHD electric field in the
Eulerian observer's orthonormal frame. Both electromagnetic half-steps use
**α Δt/2**, with the lapse α at the midpoint. Do not apply another lapse
factor to the input fields.

This is the corrected CUDA implementation used for the lapse comparison
runs. Earlier production runs used Δt/2 for each electromagnetic half-step;
this release is not a bitwise reproducer of those trajectories.

For the method see [Zou et al., Eq. 6](https://arxiv.org/abs/2410.22781)
and the [original pusher library](https://github.com/Mynghao/pusher-library).
The original library is not bundled here.

## Install and test

Use Python 3.10 or later and an NVIDIA GPU. Install CuPy for your CUDA
installation before running the pusher. For example, with CUDA 11.8, run
the following from the repository root:

```sh
python -m pip install cupy-cuda11x==13.6.0
python -m pip install .
python -m unittest -v
```

The tests generate their own grid. They check the instantaneous azimuthal
Lorentz force at three radii, geodesic angular momentum conservation,
zero electromagnetic work in the force-free test, and restart consistency.
The injection test checks comoving energy and angular moments in eight
azimuthal sectors of a ring with varying fluid velocity.

## Input and example

For the supported postradE export, convert a snapshot and its coordinate
file to a **new** directory:

```sh
python -m bhac_gr_boris.postrad data1360.blk data_grid.blk example_grid
```

The converter assumes a 256-byte header, nine little-endian float32 values
per cell (Eulerian velocity in columns 2–4 and magnetic field in 6–8,
counting from 1), and a separate headerless float32 coordinate triplet
per cell, radius varying fastest. It assumes zero radial offset and zero
polar deformation. This is not a reader for arbitrary BHAC or AMR dumps.
The output comprises grid_meta.json and six arrays of shape (Nr, Nθ, Nφ):
the covariant spatial fluid four-velocity U_i and contravariant Eulerian
magnetic field B^i. The magnetic normalization is unchanged.

```python
import numpy as np
from bhac_gr_boris import StaticGRBorisCUDA

# Illustrative initial state and force normalization, not a physical run.
x = np.array([[np.log(5.), np.pi/2, 0.]])
u = np.array([[1., 0., 1.]])
g = StaticGRBorisCUDA("example_grid", x, u, force_scale=1.,
                      r_cut=1.6, r_escape=100.)
g.advance(10, 1.e-4)
state = g.state()
print(state["status"], np.exp(state["x"][:, 0]))
```

In units G = M = c = 1, x contains (ln r, θ, φ) for this grid and u contains
the particle's **covariant spatial four-velocity** in the same basis.
For fields normalized by a magnetic unit B₀ in Gaussian units, set
force_scale to the signed q B₀ t_g / (m c). Choose the fixed coordinate
step to resolve gyration and grid crossings, and place both termination
radii inside the grid. The status codes are 0 (active), 1 (inner cut),
2 (outer cut), and 3 (numerical failure). An outer cut is not escape
to infinity.

## Independent ring injection

On a full-azimuth grid converted as above, use the following in place of
the illustrative x and u arrays:

```python
from bhac_gr_boris import sample_ring

x, u = sample_ring("example_grid", radius=5., count=65536,
                   gamma_prime=1.e6, seed=42)
```

The radius is in gravitational units and gamma_prime is the total
particle energy in the local fluid frame divided by its rest energy.
The sampler uses independent random streams for position on the full
ring and isotropic momentum direction in each local fluid frame. It
interpolates the fluid four-velocity, boosts the momenta into the FIDO
frame and returns covariant spatial four-velocities for the pusher.

This sampler was added in 0.2.0 for new calculations. The earlier
production initialization used a shared variate for the injection azimuth
and one direction cosine. A matching seed will not reproduce that ensemble.

## License

The code in this repository is released under the [MIT License](LICENSE).
