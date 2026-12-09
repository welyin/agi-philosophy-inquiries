"""Magnetic translations, real charge twist seams, and two closed holonomies."""
import argparse
import json
import math
import os
from pathlib import Path

for thread_var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[thread_var] = "1"

import numpy as np

from check import ChargedSheet


ROOT = Path(__file__).resolve().parent
TAU = 2 * math.pi


def uniform_gauge(sheet, x, y):
    sites = np.arange(sheet.sites)
    phases = np.exp(1j * (x * (sites % sheet.nx) / sheet.nx
                          + y * (sites // sheet.nx) / sheet.ny))
    return phases[sheet.r] * phases[sheet.s]


def translation(sheet, axis, sign):
    """Exterior square of X|x,y>=exp(i*2π*s*y/3)|x+1,y> and Y|x,y>=|x,y+1>."""
    sites = np.arange(sheet.sites)
    xx, yy = sites % sheet.nx, sites // sheet.nx
    if axis == 0:
        shift = (xx + 1) % sheet.nx + yy * sheet.nx
        phases = np.exp(1j * TAU * sign * yy / 3)
    else:
        shift = xx + (yy + 1) % sheet.ny * sheet.nx
        phases = np.ones(sheet.sites)
    locations = {(int(i), int(j)): n for n, (i, j) in enumerate(zip(sheet.r, sheet.s))}
    nstates = len(locations)
    out = np.zeros((nstates, nstates), complex)
    for col, (i, j) in enumerate(zip(sheet.r, sheet.s)):
        a, b = shift[i], shift[j]
        target = locations[min(a, b), max(a, b)]
        out[target, col] = phases[i] * phases[j] * (1 if a < b else -1)
    return out


def frame(sheet, x, y):
    _, seam = sheet.projected(x, y, vectors=True)
    return uniform_gauge(sheet, x, y)[:, None] * seam


def loop(sheet, base, base_frame, axis, steps, rng):
    old = base_frame
    transport = np.eye(base_frame.shape[1], dtype=complex)
    least_overlap = 1.
    for i in range(1, steps + 1):
        offset = TAU * i / steps
        dx, dy = (offset, 0) if axis == 0 else (0, offset)
        if i == steps:
            # Glue the endpoint by the actual inverse large gauge transformation.
            # Expressing endpoint vectors in G_axis F0 makes their coefficients
            # already the coordinates after applying G_axis^dagger.
            new = uniform_gauge(sheet, dx, dy)[:, None] * base_frame
        else:
            new = frame(sheet, base[0] + dx, base[1] + dy)
            if rng is not None:
                random = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
                new = new @ np.linalg.qr(random)[0]
        lhs, singular, rhs = np.linalg.svd(new.conj().T @ old)
        least_overlap = min(least_overlap, singular[-1])
        assert singular[-1] > 0.1
        transport = (lhs @ rhs) @ transport
        old = new
    return transport, least_overlap


def max_norm(a):
    return float(np.max(np.abs(a)))


def compute():
    inputs = json.loads((ROOT / "inputs.json").read_text(encoding="utf8"))
    assert inputs["size"] == [6, 3] and inputs["n_electrons"] == 2
    rng = np.random.default_rng(3782)
    report = {}
    for sign in (-1, 1):
        sheet = ChargedSheet(6, 3, sign)
        tx, ty = [translation(sheet, a, sign) for a in range(2)]
        phase = np.exp(1j * TAU * 2 * sign / 3)
        assert max_norm(tx @ ty - phase * (ty @ tx)) < 1e-12
        rows = []
        for base, steps in [((0., 0.), 6), ((0., 0.), 12), ((0.37, -0.21), 12)]:
            u = frame(sheet, *base)
            x0, y0 = u.conj().T @ tx @ u, u.conj().T @ ty @ u
            assert max_norm(tx @ u - u @ x0) < 1e-11
            assert max_norm(ty @ u - u @ y0) < 1e-11
            wx, mx = loop(sheet, base, u, 0, steps, None)
            wy, my = loop(sheet, base, u, 1, steps, None)
            for axis, original in enumerate((wx, wy)):
                rerun, _ = loop(sheet, base, u, axis, steps, rng)
                assert max_norm(original - rerun) < 1e-11
            assert max_norm(wx @ x0 @ wx.conj().T - np.exp(-1j * TAU / 3) * x0) < 1e-11
            assert max_norm(wy @ y0 @ wy.conj().T - np.exp(-2j * TAU / 3) * y0) < 1e-11
            assert max_norm(wx @ y0 - y0 @ wx) < 1e-11
            assert max_norm(wy @ x0 - x0 @ wy) < 1e-11
            comm = wx @ wy @ wx.conj().T @ wy.conj().T
            assert max_norm(comm - np.exp(1j * TAU * sign / 3) * np.eye(3)) < 1e-11
            rows.append({
                "base_twists": list(base), "segments_per_axis": steps,
                "minimum_overlap_both_loops": round(float(min(mx, my)), 9),
                "commutator_phase_in_turns": round(float(np.angle(np.trace(comm)) / TAU), 9),
                "charge_twist_weyl_relations_max_residual_bound": 1e-11,
                "independent_intermediate_frame_changes_max_residual_bound": 1e-11,
            })
        report[str(sign)] = {"integer_chern_residue_mod_3": sign % 3, "tests": rows}
    return {"orientation": "Argument of <u(theta)|u(theta+dtheta)> in +x,+y order",
            "scope": "isolated rank-three continuum projector; no absolute C from Weyl relation",
            "flux_signs": report}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    opt = parser.parse_args()
    out = compute()
    dst = ROOT / "holonomy_results.json"
    if opt.check:
        assert out == json.loads(dst.read_text(encoding="utf8"))
        print("3782 actual twists, three-state Weyl relations, fractional Chern residues verified")
    else:
        dst.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
