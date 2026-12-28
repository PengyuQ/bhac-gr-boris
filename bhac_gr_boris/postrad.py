"""Convert a uniform BHAC postradE export (not a native AMR dump)."""

import argparse
import json
from pathlib import Path
import struct

import numpy as np


def convert(snapshot, coordinates, destination):
    """Read little-endian MKS postradE with a 256-byte header and nine floats."""
    with Path(snapshot).open("rb") as stream:
        header = struct.unpack("<3i11d4i", stream.read(116))
    nr, nt, np_ = header[:3]
    a = header[4]
    if header[14:17] != (3, 3, 3) or header[13] != 0 or min(nr, nt, np_) < 2:
        raise ValueError("Expected a 3D MKS grid with hslope = 0")
    cells = nr * nt * np_
    if (Path(snapshot).stat().st_size != 256 + 36 * cells
            or Path(coordinates).stat().st_size != 12 * cells):
        raise ValueError("Unexpected grid or snapshot byte count")
    shape = (np_, nt, nr)
    g = np.memmap(coordinates, "<f4", "r", shape=shape + (3,))
    raw = np.memmap(snapshot, "<f4", "r", offset=256, shape=shape + (9,))
    axes = [g[0, 0, :, 0], g[0, :, 0, 1], g[:, 0, 0, 2]]
    meta = dict(coord="mks", nx=[nr, nt, np_], a=a, r0=0., hslope=0.,
                u_is_covariant=True, b_is_contravariant=True, fields={})
    for k, axis in enumerate(axes):
        delta = (header[8+k] - header[5+k]) / len(axis)
        centers = header[5+k] + (np.arange(len(axis)) + .5) * delta
        dims = [1, 1, 1]
        dims[2-k] = len(axis)
        if delta <= 0 or not np.allclose(g[..., k], centers.reshape(dims),
                                         atol=5e-7, rtol=1e-7):
            raise ValueError("Expected uniform, cell-centered MKS coordinates")
        meta[f"x{k+1}_min"] = float(axis[0])
        meta[f"x{k+1}_max"] = float(axis[-1])

    # Spatial metric in x1 = ln r, x2 = theta, x3 = phi (G = M = c = 1).
    r = np.exp(axes[0].astype(float))[:, None]
    theta = axes[1].astype(float)[None, :]
    sigma = r**2 + (a*np.cos(theta))**2
    s2 = np.sin(theta)**2
    h11 = (1 + 2*r/sigma)*r**2
    h13 = -a*h11*s2/r
    h33 = (r**2 + a**2 + 2*r/sigma*a**2*s2)*s2
    out = Path(destination)
    out.mkdir(parents=True, exist_ok=False)
    fields = {}
    for name in ("u1", "u2", "u3", "b1", "b2", "b3"):
        filename = name + ".npy"
        meta["fields"][name] = filename
        fields[name] = np.lib.format.open_memmap(
            out / filename, "w+", dtype=np.float32, shape=(nr, nt, np_))
    for k in range(np_):
        x, y, z = (raw[k, :, :, i].T.astype(float) for i in (1, 2, 3))
        lower = (h11*x + h13*z, sigma*y, h13*x + h33*z)
        v2 = x*lower[0] + y*lower[1] + z*lower[2]
        if not np.isfinite(v2).all() or np.any(v2 >= 1):
            raise ValueError(f"Invalid Eulerian velocity in azimuthal slice {k}")
        gamma = 1/np.sqrt(1 - np.clip(v2, 0., 1.-1e-6))
        for i in range(3):
            fields[f"u{i+1}"][:, :, k] = gamma*lower[i]
            fields[f"b{i+1}"][:, :, k] = raw[k, :, :, 5+i].T
    for field in fields.values():
        field.flush()
    (out / "grid_meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot")
    parser.add_argument("coordinates")
    parser.add_argument("destination")
    convert(**vars(parser.parse_args()))
