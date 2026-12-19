"""Exactly solvable translationally invariant harmonic crystal."""

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from research.boundary import FACTOR, BITS, PHASES, responses, spectrum


class Harmonic(Calculator):
    implemented_properties = ["forces"]

    def calculate(self, atoms=None, properties=("forces",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        x = atoms.positions.reshape((2, 2, 2, 3))
        delta = x - np.rint(x)
        self.results["forces"] = sum(
            2 * k * (np.roll(delta, 1, axis) - delta) for axis, k in enumerate([1, 2, 3])
        ).reshape((-1, 3))


def test_real_characters():
    assert np.array_equal(PHASES @ PHASES.T, 8 * np.eye(8))


def test_monoatomic_dispersion():
    cell = Atoms("Si", positions=[[0, 0, 0]], cell=np.eye(3), pbc=True, calculator=Harmonic())
    mass = cell.get_masses()[0]
    mesh = spectrum(responses(cell, 0.02), [mass])
    assert mesh[0]["frequencies_THz"] == []
    for bit, result in zip(BITS[1:], mesh[1:]):
        expected = FACTOR * np.sqrt(4 * np.dot(bit, [1, 2, 3]) / mass)
        assert np.allclose(result["frequencies_THz"], [expected] * 3, atol=0.00001)
