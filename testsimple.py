"""Tests for the linear teaching scripts (*_simple.py).

The scripts have no functions to import: each test runs a whole script with
runpy, then checks the variables it left behind and the table it printed against
the analytical results.
"""

import contextlib
import io
import os
import runpy
import unittest
import warnings

import numpy as np
import matplotlib

matplotlib.use("Agg")  # plt.show() returns at once instead of opening windows

HERE = os.path.dirname(os.path.abspath(__file__))


def run_script(name):
    """Run a script, return (its global variables, what it printed)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Agg warns that show() does nothing
        variables = runpy.run_path(os.path.join(HERE, name), run_name="__main__")
    matplotlib.pyplot.close("all")
    return variables, out.getvalue()


def table(printed):
    """Rows of the printed table whose last two columns are numbers."""
    rows = []
    for line in printed.splitlines():
        words = line.split()
        try:
            rows.append((words, float(words[-2]), float(words[-1])))
        except (ValueError, IndexError):
            continue
    return rows


class TestInfiniteWell(unittest.TestCase):
    def setUp(self):
        self.g, self.printed = run_script("infinite_well_simple.py")

    def test_energies(self):
        g = self.g
        n = np.arange(1, 6)
        exact = n**2 * np.pi**2 * g["K"] / g["a"] ** 2
        self.assertTrue(np.allclose(g["energies"][:5], exact, rtol=1e-3))

    def test_states_are_normalized(self):
        g = self.g
        norms = np.sum(g["states"][:, :5] ** 2, axis=0) * g["dx"]
        self.assertTrue(np.allclose(norms, 1))

    def test_printed_table(self):
        rows = table(self.printed)
        self.assertEqual(len(rows), 5)
        for _, numerical, exact in rows:
            self.assertAlmostEqual(numerical / exact, 1, delta=1e-3)


class TestHarmonicWell(unittest.TestCase):
    def setUp(self):
        self.g, self.printed = run_script("harmonic_well_simple.py")

    def test_energies(self):
        g = self.g
        exact = g["hbar_omega"] * (np.arange(5) + 0.5)
        self.assertTrue(np.allclose(g["energies"][:5], exact, rtol=1e-3))

    def test_states_are_normalized(self):
        g = self.g
        norms = np.sum(g["states"][:, :5] ** 2, axis=0) * g["dx"]
        self.assertTrue(np.allclose(norms, 1))

    def test_box_is_wide_enough(self):
        """The ground state must already vanish at the walls of the box."""
        g = self.g
        psi = np.abs(g["states"][:, 0])
        self.assertLess(max(psi[0], psi[-1]), 1e-6 * psi.max())


class TestHydrogenRadial(unittest.TestCase):
    def test_printed_energies(self):
        g, printed = run_script("hydrogen_simple.py")
        rows = table(printed)
        names = [words[0] for words, _, _ in rows]
        self.assertEqual(names, ["1s", "2s", "3s", "2p", "3p", "3d"])
        for _, numerical, exact in rows:
            self.assertAlmostEqual(numerical / exact, 1, delta=1e-3)
        self.assertAlmostEqual(g["rydberg"], 13.6057, places=3)


class TestHydrogenAngles(unittest.TestCase):
    def test_printed_table(self):
        g, printed = run_script("hydrogen_angles_simple.py")
        rows = table(printed)
        # n <= 3 : 1 + 4 + 9 states
        self.assertEqual(len(rows), 14)
        for words, numerical, exact in rows:
            n, l, m = int(words[0]), int(words[1]), int(words[2])
            m2, l2 = float(words[3]), float(words[4])
            self.assertTrue(abs(m) <= l < n)
            self.assertAlmostEqual(m2, m**2, delta=2e-3 * max(1, m**2))
            self.assertAlmostEqual(l2, l * (l + 1), delta=2e-3 * max(1, l * (l + 1)))
            self.assertAlmostEqual(numerical / exact, 1, delta=1e-3)
        self.assertEqual(len(g["orbitals"]), 10)  # the drawn orbitals


class TestHydrogenOrbitals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g, cls.printed = run_script("hydrogen_orbitals_simple.py")

    def test_number_of_orbitals(self):
        n_max = self.g["n_max"]
        orbitals = self.g["orbitals"]
        self.assertEqual(len(orbitals), sum(n**2 for n in range(1, n_max + 1)))
        names = [orbital[3] for orbital in orbitals]
        self.assertEqual(len(set(names)), len(names))

    def test_energies_and_l(self):
        rydberg = self.g["rydberg"]
        for n, l, i, name, energy, l2, f_phi, f_theta, u in self.g["orbitals"]:
            with self.subTest(name=name):
                self.assertAlmostEqual(energy / (-rydberg / n**2), 1, delta=1e-3)
                self.assertAlmostEqual(l2, l * (l + 1), delta=1e-3 * max(1, l * (l + 1)))

    def test_mean_radius(self):
        g = self.g
        r, dr, bohr = g["r"], g["dr"], g["bohr"]
        for n, l, i, name, energy, l2, f_phi, f_theta, u in g["orbitals"]:
            with self.subTest(name=name):
                exact = bohr * (3 * n**2 - l * (l + 1)) / 2
                self.assertAlmostEqual(np.sum(u**2 * r) * dr / exact, 1, delta=1e-3)

    def test_cos_and_sin_are_separated(self):
        """With m > 0, the two states of the same |m| must be cos and sin."""
        g = self.g
        phi = g["phi"]
        for n, l, i, name, energy, l2, f_phi, f_theta, u in g["orbitals"]:
            m = (i + 1) // 2
            if m == 0:
                continue
            with self.subTest(name=name):
                exact = np.cos(m * phi) if i % 2 == 1 else np.sin(m * phi)
                exact = exact / np.sqrt(np.sum(exact**2) * g["dphi"])
                overlap = np.sum(f_phi * exact) * g["dphi"]
                self.assertGreater(overlap, 0.999999)


if __name__ == "__main__":
    unittest.main()
