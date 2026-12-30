"""Independently replay a Studio MOS capacitor export in SI units using Python."""

import argparse
import json
import math
from pathlib import Path

from .replay_numeric import check, read_json

CONSTANTS = {
    "kelvin": 300,
    "q_C": 1.602176634e-19,
    "k_J_K": 1.380649e-23,
    "vacuum_F_m": 8.8541878188e-12,
    "siliconRelative": 11.7,
    "oxideRelative": 3.9,
    "intrinsic_cm3": 9.65e9,
    "conductionDOS_cm3": 2.8e19,
    "valenceDOS_cm3": 1.04e19,
}
SOURCES = [
    "https://physics.nist.gov/cuu/pdf/all.pdf",
    "https://doi.org/10.1063/1.1529297",
    "https://courses.ece.ucsb.edu/ECE122/122_F15Banerjee/Slides/Lecture%2011.pdf#page=16",
    "https://web.mit.edu/22.09/ClassHandouts/LBL%20Detector%20Course%20Spieler/IX-2a-Diodes.pdf",
    "https://dunham.ece.uw.edu/ee531/MOS_Basics.pdf",
    "https://engineering.purdue.edu/~ee606/downloads/T6.PDF#page=5",
]
MESHES = (96, 192, 384, 768)
DEFAULT = dict(substrate="p", logDoping=16, oxideNm=15, flatBandV=-0.15, cells=384)
Q = CONSTANTS["q_C"]
VT = CONSTANTS["k_J_K"] * CONSTANTS["kelvin"] / Q
SI = CONSTANTS["vacuum_F_m"] * CONSTANTS["siliconRelative"]
OX = CONSTANTS["vacuum_F_m"] * CONSTANTS["oxideRelative"]
NI = CONSTANTS["intrinsic_cm3"]
HALF = 60
STEP = 0.025
PROBE = 1e-4


def valid_stack(stack):
    check(isinstance(stack, dict) and stack.keys() == DEFAULT.keys(), "stack fields")
    check(stack["substrate"] in ("p", "n"), "substrate")
    check(type(stack["cells"]) is int and stack["cells"] in MESHES, "cells")
    for key, low, high in [("logDoping", 14, 17), ("oxideNm", 5, 30), ("flatBandV", -0.5, 0.5)]:
        value = stack[key]
        check(type(value) in (int, float) and low <= value <= high, key)


def bulk(stack):
    """Bulk equilibrium and small-signal material properties."""
    valid_stack(stack)
    sign = 1 if stack["substrate"] == "p" else -1
    doping = 10 ** stack["logDoping"]
    phi = VT * math.asinh(doping / (2 * NI))
    holes = NI * math.exp(sign * phi / VT)
    electrons = NI * math.exp(-sign * phi / VT)
    total = holes + electrons
    length = math.sqrt(SI * VT / (Q * total * 1e6))
    cox = OX / (stack["oxideNm"] * 1e-9)
    return dict(
        sign=sign,
        doping_cm3=doping,
        p0_cm3=holes,
        n0_cm3=electrons,
        phiV=phi,
        thermalV=VT,
        debyeNm=length * 1e9,
        p=holes / total,
        n=electrons / total,
        chargeScale=SI * VT / length,
        cox_F_m2=cox,
        beta=cox * length / SI,
        flatCap_F_m2=1 / (1 / cox + length / SI),
    )


def first_integral(m, surface):
    """Signed displacement at the surface in C/m² from the semi-infinite first integral."""
    t = surface / VT
    energy = m["n0_cm3"] * (math.expm1(t) - t) + m["p0_cm3"] * (math.expm1(-t) + t)
    return math.copysign(math.sqrt(2 * SI * Q * VT * 1e6 * energy), surface)


def analytic(m, offset):
    """Solve the Robin boundary condition with a semi-infinite silicon bulk."""
    cox = m["cox_F_m2"]
    if offset == 0:
        return dict(surfaceV=0.0, gate_C_m2=0.0, cap_F_m2=m["flatCap_F_m2"])
    lo, hi = sorted((0.0, offset))
    for _ in range(64):
        mid = (lo + hi) / 2
        if first_integral(m, mid) > cox * (offset - mid):
            hi = mid
        else:
            lo = mid
    v = (lo + hi) / 2
    charge = first_integral(m, v)
    density = Q * 1e6 * (m["n0_cm3"] * math.expm1(v / VT) - m["p0_cm3"] * math.expm1(-v / VT))
    return dict(surfaceV=v, gate_C_m2=charge, cap_F_m2=1 / (1 / cox + charge / (SI * density)))


def regime(m, surface):
    psi = m["sign"] * surface
    if psi == 0:
        return "Flat band"
    if psi < 0:
        return "Accumulation"
    if psi < m["phiV"]:
        return "Depletion"
    return "Weak inversion" if psi < 2 * m["phiV"] else "Strong inversion"


def tridiagonal(face, diagonal, rhs):
    """Eliminate from the grounded contact toward the oxide, then substitute."""
    d = diagonal.copy()
    for i in range(len(d) - 1, 0, -1):
        factor = face[i] / d[i]
        rhs[i - 1] += factor * rhs[i]
        d[i - 1] -= factor * face[i]
    rhs[0] /= d[0]
    for i in range(1, len(d)):
        rhs[i] = (rhs[i] + face[i] * rhs[i - 1]) / d[i]
    return rhs


class Grid:
    """Physical grid in metres with face capacitances and node volumes per area."""

    def __init__(self, stack, m):
        self.m = m
        self.flat = stack["flatBandV"]
        self.size = n = stack["cells"]
        log_span = math.log1p(32 * m["debyeNm"] / 0.5)
        self.x = [0.5e-9 * math.expm1(i * log_span / n) for i in range(n + 1)]
        h = [b - a for a, b in zip(self.x, self.x[1:])]
        self.volume = [(l + r) / 2 for l, r in zip([0] + h, h)]
        self.face = [m["cox_F_m2"]] + [SI / dx for dx in h]

    def solve(self, offset, start=None, profile=False):
        """Use dimensional variables, volts, C/m² and C/m³, throughout the Newton solve."""
        n, m = self.size, self.m
        v = start.copy() if start is not None else [0.0] * (n + 1)
        a, b = self.face, self.face[1:]
        holes = Q * 1e6 * m["p0_cm3"]
        electrons = Q * 1e6 * m["n0_cm3"]
        for step in range(80):
            pos = [holes * math.expm1(-t / VT) for t in v[:-1]]
            neg = [electrons * math.expm1(t / VT) for t in v[:-1]]
            charge = [(h - e) * w for h, e, w in zip(pos, neg, self.volume)]
            flux = [k * (l - r) for k, l, r in zip(a, [offset] + v, v)]
            rhs = [f - g + c for f, g, c in zip(flux, flux[1:], charge)]
            residual = max(map(abs, rhs)) / m["chargeScale"]
            diag = [
                l + r + (h + e + holes + electrons) * w / VT
                for l, r, h, e, w in zip(a, b, pos, neg, self.volume)
            ]
            delta = tridiagonal(a, diag, rhs)
            change = max(map(abs, delta)) / VT
            if residual < 1e-8 and change < 1e-10:
                break
            factor = min(1, 1.5 / change)
            for i in range(n):
                v[i] += factor * delta[i]
        else:
            raise ValueError("Independent SI solution did not converge")
        tangent = tridiagonal(a, diag, [a[0]] + [0.0] * (n - 1)) + [0.0]
        silicon = math.fsum(charge)
        net = flux[0] + silicon - flux[-1]
        occupancy = max(
            m["n0_cm3"] * math.exp(v[0] / VT) / CONSTANTS["conductionDOS_cm3"],
            m["p0_cm3"] * math.exp(-v[0] / VT) / CONSTANTS["valenceDOS_cm3"],
        )
        row = dict(
            gateV=self.flat + offset,
            surfaceV=v[0],
            gate_C_m2=flux[0],
            silicon_C_m2=silicon,
            back_C_m2=-flux[-1],
            balance_C_m2=net,
            cap_F_m2=a[0] * (1 - tangent[0]),
            occupancy=occupancy,
            iterations=step,
            residual=residual,
            region=regime(m, v[0]),
            exact=analytic(m, offset),
        )
        nodes = []
        if profile:
            for i, psi in enumerate(v):
                if i == 0 or i == n:
                    field = flux[i] / SI
                else:
                    left, right = self.x[i] - self.x[i - 1], self.x[i + 1] - self.x[i]
                    field = (right * flux[i] + left * flux[i + 1]) / ((left + right) * SI)
                nodes.append(
                    dict(
                        depthNm=self.x[i] * 1e9,
                        potentialV=psi,
                        field_V_m=field,
                        electrons_cm3=m["n0_cm3"] * math.exp(psi / VT),
                        holes_cm3=m["p0_cm3"] * math.exp(-psi / VT),
                        density_C_m3=charge[i] / self.volume[i] if i < n else 0.0,
                        response=tangent[i],
                    )
                )
        return row, v, nodes


def simulate(stack, index):
    """Recompute every exported quantity independently of the browser."""
    check(type(index) is int and 0 <= index <= 2 * HALF, "sweep index")
    m = bulk(stack)
    grid = Grid(stack, m)
    rows = [None] * (2 * HALF + 1)
    rows[HALF] = grid.solve(0)[0]
    for direction in (1, -1):
        start = None
        for i in range(1, HALF + 1):
            row, start, _ = grid.solve(i * direction * STEP, start)
            rows[HALF + i * direction] = row
    summary = dict(
        maxBalance_C_m2=max(abs(r["balance_C_m2"]) for r in rows),
        maxCapFraction=max(abs(r["cap_F_m2"] - r["exact"]["cap_F_m2"]) for r in rows)
        / m["cox_F_m2"],
        maxSurfaceV=max(abs(r["surfaceV"] - r["exact"]["surfaceV"]) for r in rows),
        maxIterations=max(r["iterations"] for r in rows),
        maxResidual=max(r["residual"] for r in rows),
        flagged=sum(r["occupancy"] >= 0.1 for r in rows),
    )
    threshold_psi = 2 * m["sign"] * m["phiV"]
    threshold = (
        stack["flatBandV"] + threshold_psi + first_integral(m, threshold_psi) / m["cox_F_m2"]
    )
    sweep = dict(material=m, thresholdV=threshold, rows=rows, summary=summary)
    offset = (index - HALF) * STEP
    point, v, profile = grid.solve(offset, profile=True)
    left, right = [grid.solve(offset + d, v)[0]["gate_C_m2"] for d in (-PROBE, PROBE)]
    refinement = [
        dict(cells=cells, **Grid(dict(stack, cells=cells), m).solve(offset)[0]) for cells in MESHES
    ]
    selected = dict(
        index=index,
        point=point,
        profile=profile,
        refinement=refinement,
        left=left,
        right=right,
        centered_F_m2=(right - left) / (2 * PROBE),
    )
    return dict(
        schema="spectra.mos-capacitor.v1",
        scope="Simulated equilibrium silicon at 300 K. Ideal SiO2 and gate work-function shift. Fully ionized uniform doping and Boltzmann carriers. Quasi-static response only.",
        constants=CONSTANTS,
        sources=SOURCES,
        stack=stack,
        caution=0.1,
        depthDebye=32,
        gradeNm=0.5,
        probeV=PROBE,
        stepV=STEP,
        sweep=sweep,
        selected=selected,
    )


def compare(actual, expected, path="study", key=""):
    if isinstance(expected, dict):
        check(isinstance(actual, dict) and actual.keys() == expected.keys(), path + " fields")
        for k, v in expected.items():
            compare(actual[k], v, path + "." + k, k)
    elif isinstance(expected, list):
        check(isinstance(actual, list) and len(actual) == len(expected), path + " length")
        for i, v in enumerate(expected):
            compare(actual[i], v, f"{path}[{i}]")
    elif isinstance(expected, float):
        check(type(actual) in (float, int) and abs(actual) < 1e100, path)
        # Last-bit cancellation differs between SI and normalized flux differences.
        tol = {
            "residual": 1e-9,
            "maxResidual": 1e-9,
            "maxCapFraction": 2e-10,
            "field_V_m": 1e-3,
            "density_C_m3": 1e-7,
            "balance_C_m2": 5e-13,
            "maxBalance_C_m2": 5e-13,
            "back_C_m2": 1e-19,
            "centered_F_m2": 1e-11,
        }.get(key, 1e-11)
        check(math.isclose(actual, expected, abs_tol=tol, rel_tol=1e-8), path)
    else:
        check(type(actual) is type(expected) and actual == expected, path)


def replay(report):
    check(isinstance(report, dict) and report.get("schema") == "spectra.mos-capacitor.v1", "schema")
    check(report.get("constants") == CONSTANTS, "physical constants")
    for key, value in (
        ("caution", 0.1),
        ("stepV", STEP),
        ("probeV", PROBE),
        ("gradeNm", 0.5),
        ("depthDebye", 32),
    ):
        check(report.get(key) == value, key)
    selected = report.get("selected")
    check(isinstance(selected, dict), "selected")
    expected = simulate(report.get("stack"), selected.get("index"))
    compare(report, expected)
    # Cancellation noise is platform-dependent. Recheck sign, limits and
    # accounting directly on the exported values as well.
    rows = report["sweep"]["rows"]
    for point in rows + [selected["point"]] + selected["refinement"]:
        check(0 <= point["residual"] < 1e-8, "residual")
        closure = point["gate_C_m2"] + point["silicon_C_m2"] + point["back_C_m2"]
        check(abs(closure - point["balance_C_m2"]) < 1e-18, "charge balance")
    summary = report["sweep"]["summary"]
    check(summary["maxResidual"] == max(r["residual"] for r in rows), "maxResidual")
    check(
        summary["maxBalance_C_m2"] == max(abs(r["balance_C_m2"]) for r in rows), "maxBalance_C_m2"
    )
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, help="Exported MOS study JSON")
    args = parser.parse_args()
    try:
        result = replay(read_json(args.study.read_bytes()))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print("Verified MOS study against an independent SI solution")
    print(json.dumps(result["sweep"]["summary"], indent=2))


if __name__ == "__main__":
    main()
