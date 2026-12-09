"""Nonlinear, neutral transfer of one excitation between two planes, with all clocks free."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
LXY, LZ = 8, 12
ANGLE, GAIN = 0.06346488749200994, 0.6334456339281676


def finite_hamiltonians():
    """Magnetic translations reduce the original four spatial/leg copies without discarding states."""
    c, s = math.cos(ANGLE), math.sin(ANGLE)
    momenta = 2*math.pi*np.arange(LXY//4 + 1)/LXY
    band = 2*(c*np.sin(momenta) - s*np.sin(3*momenta))
    pairs = Counter()
    for i in range(LXY//2):
        for j in range(LXY//2):
            pair = sorted((min(i, LXY//2-i), min(j, LXY//2-j)))
            pairs[tuple(pair)] += 1
    shift = np.roll(np.eye(LZ), 1, axis=1)
    long_shift = np.linalg.matrix_power(shift, 3)
    kinetic = -1j*(c*(shift-shift.T) - s*(long_shift-long_shift.T))
    parity = np.diag((-1.)**np.arange(LZ))
    hs, ws = [], []
    for (i, j), multiplicity in pairs.items():
        transverse = np.hypot(band[i], band[j])*np.eye(LZ)
        for leg in range(1, 5):
            mass = 2*math.cos(leg*math.pi/5)*GAIN*(c+s)
            off_diagonal = kinetic + mass*parity
            hs.append(np.block([[transverse, off_diagonal], [off_diagonal, -transverse]]))
            ws.append(2*multiplicity/LXY**2)
    assert abs(sum(ws)*LZ - 2*LZ) < 1e-12
    return np.array(hs), np.array(ws)


def sea(rates, blocks):
    base, weights = blocks
    leg = np.sqrt(np.tile(rates, 2))
    energies, states = np.linalg.eigh(base * leg[None, :, None] * leg[None, None, :])
    assert np.all(energies[:, LZ-1] < 0) and np.all(energies[:, LZ] > 0)
    occupied = energies[:, :LZ]
    # dE/dN_j = sum_occ E |psi_j|²/N_j, with the two spatial partners counted.
    diagonal = (abs(states[:, :, :LZ])**2 @ occupied[:, :, None])[:, :, 0]
    gradient = weights @ (diagonal[:, :LZ] + diagonal[:, LZ:]) / rates
    return float(weights @ occupied.sum(axis=1)), gradient


def tangent_gradient(rates, blocks, source, basis):
    energy, sea_gradient = sea(rates, blocks)
    return basis.T @ (sea_gradient + source), energy


def hessian(rates, blocks, source, basis):
    step = 2.e-5
    columns = []
    for direction in basis.T:
        plus, _ = tangent_gradient(rates + step*direction, blocks, source, basis)
        minus, _ = tangent_gradient(rates - step*direction, blocks, source, basis)
        columns.append((plus-minus)/(2*step))
    matrix = np.column_stack(columns)
    return (matrix + matrix.T)/2


def loaded(blocks, baseline, basis, separation, gap):
    source = np.zeros(LZ)
    source[0], source[separation] = gap, -gap
    rates = np.ones(LZ)
    homogeneous_hessian = hessian(rates, blocks, source, basis)
    linear_change = -basis @ np.linalg.solve(homogeneous_hessian, basis.T @ source)
    for _ in range(10):
        gradient, _ = tangent_gradient(rates, blocks, source, basis)
        if max(abs(gradient)) < 2.e-12:
            break
        matrix = hessian(rates, blocks, source, basis)
        increment = basis @ np.linalg.solve(matrix, -gradient)
        assert min(rates + increment) > 0
        rates += increment
    energy, energy_gradient = sea(rates, blocks)
    total_gradient = energy_gradient + source
    excess = energy-baseline
    tag_work = float(source @ rates)
    residual = LZ*float(np.ptp(total_gradient))
    assert min(rates) > 0 and abs(rates.mean()-1) < 1.e-12 and residual < 1.e-9
    assert tag_work < -excess < 0
    return {
        "separation": separation, "transfer_gap": gap, "rates": rates.tolist(),
        "tag_source_minus_sink_rate": float(rates[0]-rates[separation]),
        "linear_prediction_of_same_difference": float(linear_change[0]-linear_change[separation]),
        "remote_probe_layer_1_minus_4_rate": float(rates[1]-rates[4]),
        "remote_probe_phase_gap_one_duration_four": float(4*(rates[1]-rates[4])),
        "clock_at_2_vs_3": float(rates[2]/rates[3]),
        "sea_energy_increase_per_column": excess, "tag_energy_change_per_column": tag_work,
        "total_energy_change_per_column": excess + tag_work,
        "global_optimality_residual_bound_per_column": residual,
        "smallest_plane_uniform_tangent_curvature": float(np.linalg.eigvalsh(
            hessian(rates, blocks, source, basis))[0]),
    }


def run():
    blocks = finite_hamiltonians()
    baseline, gradient = sea(np.ones(LZ), blocks)
    assert np.ptp(gradient) < 1.e-12 and abs(gradient.sum()-baseline) < 1.e-12
    # Orthonormal columns span all mean-zero layer displacements.
    differences = np.eye(LZ)[:, :-1] - np.eye(LZ)[:, -1:]
    basis = np.linalg.qr(differences, mode="reduced")[0]
    rows = [loaded(blocks, baseline, basis, distance, gap)
            for distance, gap in [(6, .010), (6, .06), (6, -.06), (1, .06)]]
    assert np.max(abs(np.roll(rows[1]["rates"], 6) - rows[2]["rates"])) < 1.e-11
    return {"shape": [LXY, LXY, LZ], "theta": ANGLE, "internal_gain": GAIN,
            "flat_sea_energy_per_column": baseline, "loads": rows}


def verify(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            verify(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            verify(x, y)
    else:
        assert math.isclose(a, b, rel_tol=4.e-7, abs_tol=5.e-10), (a, b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    data = run()
    dest = HERE / "independent_results.json"
    if parser.parse_args().check:
        verify(data, json.loads(dest.read_text(encoding="utf8")))
        print("3423 nonlinear charge-balanced clock source and global energy bound verified")
    else:
        dest.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
