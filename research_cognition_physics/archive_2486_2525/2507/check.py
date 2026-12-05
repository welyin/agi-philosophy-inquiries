"""Check the same charged loop by two energy measurements and a path readout."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
A = CONFIG["electric_coefficient"]
Q = CONFIG["charge"]


def shift(size, step):
    return np.roll(np.eye(size), step, axis=0)


def rotor(cutoff, offset, harmonics, beta=None):
    n = np.arange(-cutoff, cutoff + 1, dtype=float)
    cosines = {m: (shift(len(n), m) + shift(len(n), -m)) / 2
               for m in set(harmonics) | {Q}}
    h = np.diag(A * (n - offset)**2)
    curvature = np.zeros_like(h)
    for m, strength in harmonics.items():
        h -= strength * cosines[m]
        curvature += m**2 * strength * cosines[m]
    energy, basis = np.linalg.eigh(h)
    weights = np.zeros(len(n))
    if beta is None:
        weights[0] = 1
    else:
        weights = np.exp(-beta * (energy - energy.min()))
        weights /= weights.sum()
    rho = (basis * weights) @ basis.T
    nbar = np.diag(rho) @ n
    variance = np.diag(rho) @ (n-nbar)**2
    curvature_mean = np.sum(rho * curvature)
    work = {}
    for step in (Q, -Q):
        amp = basis.T @ shift(len(n), step) @ basis
        joint = amp**2 * weights
        np.testing.assert_allclose(joint.sum(axis=0), weights, atol=1e-12)
        gain = energy[:, None] - energy[None, :]
        mean = np.sum(joint * gain)
        centred = gain - mean
        work[str(step)] = [mean, np.sum(joint * centred**2), np.sum(joint * centred**3)]
    avg_third = (work[str(Q)][2] + work[str(-Q)][2]) / 2
    predicted = 2 * A**2 * Q**2 * curvature_mean
    return {"work_mean_variance_central_third": work, "mean_electric_number": nbar,
            "electric_number_variance": variance, "six_loop_signed_fringe": np.sum(rho*cosines[Q]),
            "readout_curvature": curvature_mean, "symmetric_work_third": avg_third,
            "predicted_symmetric_work_third": predicted, "cyclic_regulator_abs_error": abs(avg_third-predicted)}


def matched_weak_field(m, target):
    # Near J=0 the unique ground state lies in the flux-0 modulo m sector.
    n = m * np.arange(-9, 10, dtype=float)
    cos = (np.diag(np.ones(len(n)-1),1) + np.diag(np.ones(len(n)-1),-1))/2
    def second(strength):
        state = np.linalg.eigh(np.diag(A * n**2) - strength*cos)[1][:,0]
        return (state**2) @ n**2
    lo, hi = 0., A/2
    assert second(lo) < target < second(hi)
    for _ in range(48):
        mid = (lo+hi)/2
        if second(mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def synthesise():
    # The shift is diagonal in angle on this test grid. The control is a real qubit.
    j = CONFIG["sixth_harmonic"]
    time = .7
    grid = np.arange(61)*2*np.pi/61
    x = np.array([[0.,1.],[1.,0.]])
    eye = np.eye(2)
    errors = []
    for M in (1,4,16,64):
        maximum = 0.
        for theta in grid:
            phase = np.exp(1j * Q * theta)
            plus = np.array([[0,phase.conjugate()],[phase,0]])
            minus = plus.conjugate()
            angle = time*j/(2*M)
            def pulse(mat):
                return np.cos(angle)*eye+1j*np.sin(angle)*mat
            implemented = np.linalg.matrix_power(pulse(plus) @ pulse(minus),M)
            angle0 = time*j*np.cos(Q*theta)
            expected = np.cos(angle0)*eye + 1j*np.sin(angle0)*x
            maximum = max(maximum,np.linalg.norm(implemented-expected,2))
        bound = (j*time)**2/(4*M)
        assert maximum <= bound+1e-12
        errors.append([M,maximum,bound])
    return errors


def evaluate():
    h = {Q:CONFIG["sixth_harmonic"]}
    series = [rotor(c, CONFIG["offset"], h, CONFIG["inverse_temperature"]) for c in CONFIG["cutoffs"]]
    main = series[-1]
    assert max(r["cyclic_regulator_abs_error"] for r in series[-2:]) < 1e-8
    for step in (Q,-Q):
        w = main["work_mean_variance_central_third"][str(step)]
        expected_mean = A*Q**2+2*A*step*(main["mean_electric_number"]-CONFIG["offset"])
        np.testing.assert_allclose(w[:2], [expected_mean,(2*A*Q)**2*main["electric_number_variance"]],atol=1e-9)
    jf = Q**2*h[Q]*main["six_loop_signed_fringe"]
    np.testing.assert_allclose(main["symmetric_work_third"],2*A**2*Q**2*jf,atol=1e-9)

    # Two stationary preparations at the same zero-temperature limit, with
    # identical first/second work moments and zero sixth fringe.
    target = .0002
    matched = []
    for m in (12,18):
        strength = matched_weak_field(m,target)
        r = rotor(72, 0., {m:strength})
        assert abs(r["electric_number_variance"]-target)<1e-10
        assert abs(r["six_loop_signed_fringe"])<1e-10
        assert r["cyclic_regulator_abs_error"]<1e-9
        matched.append({"m":m,"strength":strength,"checks":r})
    assert matched[1]["checks"]["symmetric_work_third"] > 2*matched[0]["checks"]["symmetric_work_third"]
    return {"same_six_packet_model":main,
            "finite_cutoff_check":[[c,r["symmetric_work_third"],r["cyclic_regulator_abs_error"]]
            for c,r in zip(CONFIG["cutoffs"],series)],"matched_competing_harmonics":matched,
            "control_product_grid_errors_and_analytic_bounds":synthesise()}


def tidy(value):
    if isinstance(value,dict):
        return {k:tidy(v) for k,v in value.items()}
    if isinstance(value,list):
        return [tidy(v) for v in value]
    if isinstance(value,(float,np.floating)):
        val = round(float(value), 8)
        return 0.0 if val == 0 else val
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = (json.dumps(tidy(evaluate()),indent=2)+"\n").encode()
    output = HERE/"results.json"
    if args.check:
        assert output.read_bytes()==data
    else:
        output.write_bytes(data)
    print("2507",hashlib.sha256(data).hexdigest()[:12])
