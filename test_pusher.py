"""Run with python -m unittest -v. No scientific data files required."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from bhac_gr_boris import StaticGRBorisCUDA, sample_ring


def sample_grid(root):
    shape = (16, 12, 16)
    meta = dict(coord="mks", nx=shape, a=0., r0=0., hslope=0.,
                u_is_covariant=True, b_is_contravariant=True, fields={},
                x1_min=0., x1_max=4., x2_min=.1, x2_max=np.pi-.1,
                x3_min=np.pi/16, x3_max=2*np.pi-np.pi/16)
    for name in ("u1", "u2", "u3", "b1", "b2", "b3"):
        meta["fields"][name] = name + ".npy"
        np.save(root / (name + ".npy"), np.full(shape, float(name=="b2"), np.float32))
    (root / "grid_meta.json").write_text(json.dumps(meta))


class InjectionTests(unittest.TestCase):
    def test_independent_comoving_directions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample_grid(root)
            meta = json.loads((root / "grid_meta.json").read_text())
            meta["a"] = .9375
            (root / "grid_meta.json").write_text(json.dumps(meta))
            # A moving fluid with azimuthally varying U_theta, including the seam.
            phi = (np.arange(16) + .5)*2*np.pi/16
            field = np.broadcast_to(5.*np.sin(phi), meta["nx"]).astype(np.float32)
            np.save(root / "u2.npy", field)
            args = (root, 5., 65536, 10.)
            x, u = sample_ring(*args, seed=42)
            xa, ua = sample_ring(*args, seed=42)
            np.testing.assert_array_equal(x, xa)
            np.testing.assert_array_equal(u, ua)

        # Invert the basis change and boost using a different interpolation path.
        r = np.exp(x[:, 0])
        np.testing.assert_allclose(r, 5.)
        np.testing.assert_allclose(x[:, 1], np.pi/2)
        p = u/r[:, None]
        p[:, 2] += meta["a"]*u[:, 0]/r**2
        p[:, 0] /= np.sqrt(1.+2./r)
        U = np.interp(x[:, 2], phi, field[0, 0], period=2*np.pi)/r
        gf = np.sqrt(1.+U**2)
        E = np.sqrt(1.+np.sum(p*p, axis=1))
        np.testing.assert_allclose(gf*E-U*p[:, 1], 10., rtol=1e-12)
        p[:, 1] = gf*p[:, 1]-U*E
        n = p/np.sqrt(99.)
        np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1., atol=1e-12, rtol=0.)
        for sector in np.array_split(n[np.argsort(x[:, 2])], 8):
            np.testing.assert_allclose(sector.mean(axis=0), 0., atol=.03)
            np.testing.assert_allclose(sector.T @ sector/len(sector), np.eye(3)/3, atol=.03)
        self.assertLess(np.max(abs(np.corrcoef(x[:, 2], n.T)[0, 1:])), .02)


class PusherTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        sample_grid(self.root)
        self.r = np.array([3., 5., 10.])
        self.x = np.column_stack((np.log(self.r), np.full(3, np.pi/2), [0., 2., 4.]))
        self.u = np.zeros_like(self.x)
        self.u[:, 0] = self.r

    def test_lapse(self):
        # At the equator for zero spin, fluid at rest in the FIDO tetrad,
        # B^theta = 1, and q/m = 1. Axisymmetry eliminates geometric torque.
        # d u_phi/dt = r * alpha * v^hat_r * B^hat_theta.
        g = StaticGRBorisCUDA(self.root, self.x, self.u, tolerance=1e-12)
        dt = 1e-7
        g.advance(1, dt)
        state = g.state()
        np.testing.assert_array_equal(state["status"], 0)
        alpha = (1 + 2/self.r)**(-.5)
        expected = self.r**2*alpha**2 / np.sqrt(1+alpha**2)
        np.testing.assert_allclose(state["u"][:, 2]/dt, expected, rtol=2e-6)

    def test_geodesic_and_restart(self):
        def pusher():
            return StaticGRBorisCUDA(self.root, self.x, self.u, force_scale=0.,
                                     energy_ledger=True)
        full = pusher()
        full.advance(10, 1e-3)
        end = full.state()
        np.testing.assert_array_equal(end["status"], 0)
        np.testing.assert_array_equal(end["u"][:, 2], 0.)
        np.testing.assert_allclose(end["diag_em_work"], 0., atol=1e-14, rtol=0.)
        split = pusher()
        split.advance(4, 1e-3)
        resumed = pusher()
        resumed.restore_state(split.state(), current_step=4)
        resumed.advance(6, 1e-3)
        result = resumed.state()
        for key in ("x", "u", "status", "accepted_steps"):
            np.testing.assert_allclose(result[key], end[key], atol=1e-13, rtol=1e-13)
