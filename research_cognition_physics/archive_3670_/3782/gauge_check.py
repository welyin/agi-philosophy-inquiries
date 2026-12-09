"""Check the distinction between a seam electromotive force and a uniform one."""
import argparse
import json
import math
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from check import ChargedSheet

HERE = Path(__file__).resolve().parent
TAU = 2 * math.pi


def antiherm_error(operator):
    return float(np.linalg.norm(operator - operator.conj().T, 2))


def positions(sheet):
    sites = np.arange(sheet.sites)
    pos = np.array([sites % sheet.nx / sheet.nx, sites // sheet.nx / sheet.ny])
    return pos[:, sheet.r] + pos[:, sheet.s]


def many_hamiltonian(sheet, theta, penalty):
    _, orbitals = sheet.orbital_frame(*theta)
    h = penalty * (np.eye(sheet.sites) - orbitals @ orbitals.conj().T)
    return sheet.pair_hamiltonian(h) + np.diag(sheet.contact)


def seam_frame(sheet, theta, penalty):
    if penalty is None:
        return sheet.projected(*theta, vectors=True)[1]
    return np.linalg.eigh(many_hamiltonian(sheet, theta, penalty))[1][:, :3]


def polar(overlap):
    u, s, vh = np.linalg.svd(overlap)
    return u @ vh, min(s)


def comparison(sheet, position, base, penalty, n):
    start = seam_frame(sheet, base, penalty)
    loops = [[], [], []]
    minimum_overlap = 1.
    for axis in (0, 1):
        previous = start
        offset = np.eye(2)[axis]
        base_angle = np.array(base)
        gold = np.exp(1j * (base_angle @ position))
        nets = [np.eye(3, dtype=complex) for _ in range(3)]
        for j in range(1, n + 1):
            theta = base_angle + TAU * j / n * offset
            current = start if j == n else seam_frame(sheet, theta, penalty)
            gnew = np.exp(1j * (theta @ position))
            # Kato overlaps in native seam frames, in uniform frames, and from
            # the moving-frame compensating on-site kick in the native seam frames.
            overlap_s = current.conj().T @ previous
            overlap_u = (gnew[:, None] * current).conj().T @ (gold[:, None] * previous)
            kick = np.exp(-1j * TAU / n * position[axis])
            overlap_c = current.conj().T @ (kick[:, None] * previous)
            for m, overlap in enumerate([overlap_s, overlap_u, overlap_c]):
                step, smallest = polar(overlap)
                minimum_overlap = min(minimum_overlap, smallest)
                nets[m] = step @ nets[m]
            previous, gold = current, gnew
        for k in range(3):
            loops[k].append(nets[k])
    expected = np.exp(1j * TAU / 3) * np.eye(3)
    result = {"minimum_overlap": float(minimum_overlap)}
    for mode, (wx, wy) in zip(["seam_only", "uniform", "seam_compensated"], loops):
        comm = wx @ wy @ wx.conj().T @ wy.conj().T
        result[mode] = {"eigenphases_turns": sorted(np.angle(np.linalg.eigvals(comm)) / TAU),
                        "spectral_distance_to_central_phase": float(np.linalg.norm(comm-expected, 2))}
    result["uniform_vs_compensated_max_loop_distance"] = max(
        float(np.linalg.norm(loops[1][j] - loops[2][j], 2)) for j in (0,1))
    assert result["seam_only"]["spectral_distance_to_central_phase"] > 1.8
    assert result["uniform"]["spectral_distance_to_central_phase"] < 1e-10
    assert result["uniform_vs_compensated_max_loop_distance"] < 1e-10
    return result


def instantaneous_sign(sheet, position):
    # hbar=1.  Test the transformed Schroedinger generator on a generic state.
    theta = np.array([.21, -.34])
    speed = np.array([.7, -.35])
    g = np.exp(1j * (theta @ position))
    rates = speed @ position
    hs = many_hamiltonian(sheet, theta, 200)
    hu = g[:, None] * hs * g.conj()[None, :]
    rng = np.random.default_rng(3782)
    state = rng.normal(size=len(g)) + 1j * rng.normal(size=len(g))
    state /= np.linalg.norm(state)
    dt = 1e-5
    dg = (np.exp(1j * ((theta+dt*speed) @ position)) -
          np.exp(1j * ((theta-dt*speed) @ position))) / (2*dt)
    # i d(G psi)/dt = i (dG) psi + G Hs' psi
    target = hu @ (g * state)
    corrected = 1j * dg * state + g * (hs @ state + rates * state)
    wrong = 1j * dg * state + g * (hs @ state - rates * state)
    assert antiherm_error(hu) < 1e-10
    assert np.linalg.norm(target-corrected) < 1e-8
    assert np.linalg.norm(target-wrong) > .1
    return {"correct_sign_residual_below": 1e-8,
            "wrong_sign_residual": float(np.linalg.norm(target-wrong))}


def run():
    sheet = ChargedSheet(6, 3, 1)
    position = positions(sheet)
    table = {}
    for name, penalty, base, meshes in [
        ("projected_origin",None,(0.,0.),(32,96,192)),
        ("finite_penalty_200_origin",200.,(0.,0.),(32,96)),
        ("projected_second_base",None,(.37,-.21),(96,)),
    ]:
        table[name] = {str(n): comparison(sheet,position,base,penalty,n) for n in meshes}
    return {"sign_test": instantaneous_sign(sheet, position), "loops": table}


def compact(x):
    if isinstance(x, dict):
        return {k: compact(v) for k,v in x.items()}
    if isinstance(x, list):
        return [compact(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return 0. if abs(x)<2e-11 else round(float(x),9)
    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    out = compact(run())
    dst = HERE / "gauge_results.json"
    if options.check:
        assert json.loads(dst.read_text(encoding="utf8")) == out
        print("3782: seam, uniform and compensated-seam transports and scalar-potential sign verified.")
    else:
        dst.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")