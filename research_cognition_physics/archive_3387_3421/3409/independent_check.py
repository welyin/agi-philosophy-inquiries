"""Finite-mass evolution of a compact packet in either real dark standing-wave sector."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
MU = 64.
SPRINGS = (2., 3.)
AXIS_WEIGHTS = (.3, .2)
HALF_WIDTH = .8
TIMES = (.08, 1., 4.)


def simulate(R, parity, n, max_dt, side=8.):
    x = (np.arange(n) - n//2) * (side/n)
    X, Y = x[:, None], x[None, :]
    K = 2*np.pi*np.fft.fftfreq(n, d=side/n)
    Kx, Ky = K[:, None], K[None, :]
    kinetic = (Kx**2 + Ky**2) / (2*MU)
    potential = (SPRINGS[0]*X**2 + SPRINGS[1]*Y**2)/2
    trap = np.maximum(0, 1-(x/HALF_WIDTH)**2)**6
    env = np.outer(trap, trap)
    env /= np.linalg.norm(env)
    if parity == "cosine":
        trig, derivative = np.cos, lambda z: -np.sin(z)
    else:
        trig, derivative = np.sin, np.cos
    sx, sy = np.sqrt(AXIS_WEIGHTS)
    ax = 2*sx*trig((R[0]+X)/2)
    ay = 2*sy*trig((R[1]+Y)/2)
    dx = sx*derivative((R[0]+X)/2)
    dy = sy*derivative((R[1]+Y)/2)
    strength = np.hypot(ax, ay)
    nonzero = np.maximum(strength, 1e-15)
    bx, by = ax/nonzero, ay/nonzero
    local_BH = ((ay*dx)**2+(ax*dy)**2)/(nonzero**4 * 2*MU)
    state = np.stack([np.zeros_like(strength), -by*env, bx*env]).astype(complex)
    axes = (-2,-1)

    def T(field):
        return np.fft.ifft2(kinetic * np.fft.fft2(field, axes=axes), axes=axes)

    def estimate(field):
        return float(np.vdot(field, T(field)).real)

    recoil = 1/(8*MU)
    matter_source = ax*T(state[1]) + ay*T(state[2])
    centre = n//2
    fixed_bright = -ax*by[centre,centre]+ay*bx[centre,centre]
    extra = estimate(state) - estimate(env)
    bh_mean = float(np.sum(env**2*local_BH))
    inside = env > 0
    assert float(np.min(strength[inside])) > .25
    def diagnostics(s):
        prob = np.abs(s)**2
        f = np.fft.fft2(s, axes=axes, norm="ortho")
        kprob = (np.abs(f)**2).sum(axis=0)
        force_overlap = (s[0].conj()*s[1]).real, (s[0].conj()*s[2]).real
        total_energy = (kinetic*kprob).sum() + (potential * prob.sum(axis=0)).sum() + recoil*prob[1:].sum()
        total_energy += 2 * (s[0].conj()*(ax*s[1]+ay*s[2])).real.sum()
        return {
            "matter_probability": float(prob[0].sum()),
            "relative_momentum": [float((Kx*kprob).sum()), float((Ky*kprob).sum())],
            "interaction_force_on_relative_coordinate": [
                float(-2*(dx*force_overlap[0]).sum()), float(-2*(dy*force_overlap[1]).sum())],
            "energy": float(total_energy), "norm_error": abs(float(prob.sum())-1),
            "probability_outside_central_half_box": float(prob[:, (abs(X)>side/4)|(abs(Y)>side/4)].sum())
        }

    initial = diagnostics(state)
    rows, last = [], 0.
    bright_energy = np.hypot(strength, recoil/2)
    for time in TIMES:
        steps = math.ceil((time-last)/max_dt)
        dt = (time-last)/steps
        free = np.exp(-.5j*dt*kinetic)
        phase = np.exp(-1j*dt*(potential+recoil/2))
        phase_dark = np.exp(-1j*dt*(potential+recoil))
        c = np.cos(dt*bright_energy)
        w = -1j*np.sin(dt*bright_energy)/bright_energy
        for _ in range(steps):
            state = np.fft.ifft2(free*np.fft.fft2(state, axes=axes), axes=axes)
            m, fx, fy = state
            b, d = bx*fx+by*fy, -by*fx+bx*fy
            new_m = phase*(c*m+w*(-recoil*m/2+strength*b))
            new_b = phase*(c*b+w*(strength*m+recoil*b/2))
            new_d = phase_dark*d
            state = np.stack([new_m, bx*new_b-by*new_d, by*new_b+bx*new_d])
            state = np.fft.ifft2(free*np.fft.fft2(state, axes=axes), axes=axes)
        row = diagnostics(state)
        row["time"] = time
        row["energy_drift"] = row["energy"]-initial["energy"]
        rows.append(row)
        last = time
    return {
        "local_BH_at_centre": float(local_BH[centre,centre]),
        "packet_average_BH": bh_mean, "direct_extra_kinetic": extra,
        "initial_total_energy": initial["energy"],
        "min_local_bright_coupling_in_initial_support": float(np.min(strength[inside])),
        "initial_matter_probability_over_t4": float(np.vdot(matter_source,matter_source).real)/4,
        "uniform_dark_spinor_control_probability_over_t2": float(np.sum((env*fixed_bright)**2)),
        "time_series": rows,
    }


def results():
    out = {"mu": MU, "springs": list(SPRINGS), "packet_halfwidth": HALF_WIDTH,
           "periodic_box_side": 8, "positions": {}}
    for name, R in (("working_point", [np.pi/3, -np.pi/2]), ("other_geometry", [2*np.pi/3, np.pi/4])):
        out["positions"][name] = {"R": R}
        for parity in ("cosine", "sine"):
            coarse = simulate(R, parity, 80, .06)
            fine = simulate(R, parity, 112, .03)
            fine["max_change_matter_probability_under_refinement"] = max(
                abs(a["matter_probability"]-b["matter_probability"])
                for a,b in zip(coarse["time_series"], fine["time_series"]))
            assert abs(fine["direct_extra_kinetic"]-fine["packet_average_BH"]) < 1e-8
            assert fine["max_change_matter_probability_under_refinement"] < 5e-6
            assert max(r["norm_error"] for r in fine["time_series"]) < 2e-11
            assert max(r["probability_outside_central_half_box"] for r in fine["time_series"]) < 1e-5
            early = fine["time_series"][0]
            assert abs(early["matter_probability"]/early["time"]**4 / fine["initial_matter_probability_over_t4"]-1) < .02
            out["positions"][name][parity] = fine
    return out


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key], b[key])
    elif isinstance(a, list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=2e-8,abs_tol=8e-12), (a,b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    opt = parser.parse_args()
    saved = HERE / "independent_results.json"
    result = results()
    if opt.check:
        compare(result, json.loads(saved.read_text(encoding="utf-8")))
        print("3409 independent --check passed")
    else:
        saved.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
