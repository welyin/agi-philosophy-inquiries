"""Full trapezoid evolution. Integrate the fast phases of each first Dyson insertion exactly."""
import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("work_checks", HERE / "independent_check.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
np = base.np


def sinc_derivative(x):
    small = abs(x) < 0.001
    y = x[small]
    result = np.empty_like(x)
    result[small] = y * (-1/3 + y**2 * (1/30 - y**2 / 840))
    y = x[~small]
    result[~small] = (np.cos(y) - np.sin(y)/y) / y
    return result


def ramp(state, h0, d, s, begin, end, duration, count, phase, omega):
    dt = duration/count
    dqdt = (end-begin) / duration
    energy_shift = np.diag(-phase*dqdt*s/omega)
    error_integral = omega*abs(dqdt)*np.max(abs(d))*dt**2/4
    # Both the exact and surrogate unitary have the same first-order integral.
    error = 2*count*(math.expm1(error_integral)-error_integral)
    for i in range(count):
        q = begin + (i+.5)*(end-begin)/count
        e, v = np.linalg.eigh(h0 + np.diag(q*d) + energy_shift)
        args = omega * dt*(e[:, None]-e[None, :])/2
        inserted = (-1j * omega * dqdt * dt**2 / 2 * sinc_derivative(args)
                    * (v.conj().T @ (d[:, None]*v)))
        assert np.max(abs(inserted-inserted.conj().T)) < 1e-12
        k, u = np.linalg.eigh(inserted)
        half = np.exp(-.5j*omega*dt*e)
        frame = half[:, None]*(v.conj().T @ state)
        middle = u @ (np.exp(-1j*k)[:, None]*(u.conj().T @ frame))
        state = v @ (half[:, None]*middle)
    return state, error


def evaluate(cfg):
    p = base.read(cfg["source"])
    old = base.read(p["sheet"])
    f = old["interaction_over_h_GHz"]
    omega = 2*np.pi*f
    sam = base.seven.Sample(p["flux_sector"], old, base.read(p["electrode"]))
    _, _, bare = sam.matrices(*p["fixed_twists_rad"])
    def site(xy):
        return sam.occ[:, xy[0]+sam.nx*xy[1]]
    a, b = site(p["A"]), site(p["B"])
    h = bare + np.diag(sam.u*a)
    e, v = np.linalg.eigh(h)
    q = p["amplitude_q"]
    d = b-a
    e1, v1 = np.linalg.eigh(h + np.diag(q*d))
    gap = e[:, None]-e[None, :]
    result = {}
    for t in cfg["durations_ns"]:
        for r in cfg["rises_ns"]:
            assert 0 < r <= t
            for phase in p["phase_slope_rad"]:
                for n in cfg["mesh_per_ramp"]:
                    state, err = ramp(v, h, d, b, 0, q, r, n, phase, omega)
                    state = v1 @ (np.exp(-1j*omega*(t-r)*e1)[:, None] * (v1.conj().T @ state))
                    state, err2 = ramp(state, h, d, b, q, 0, r, n, phase, omega)
                    assert np.linalg.norm(state.conj().T @ state-np.eye(len(v))) < 1e-9
                    trans = abs(v.conj().T @ state)**2
                    for temp in p["temperature_K"]:
                        w = base.thermal(e, base.seven.HK * f*1e9/temp)
                        joint = trans*w
                        mean = np.sum(joint*gap)
                        rms = np.sqrt(np.sum(joint*gap**2))
                        delta = err + err2
                        bound = 2*rms*delta + np.ptp(e)*delta**2
                        result[f"{t},{r},{phase},{n},{temp}"] = {
                            "mean_over_h_Hz": float(mean*f*1e9),
                            "rms_over_h_Hz": float(rms*f*1e9),
                            "analytic_truncation_halfwidth_over_h_Hz": float(bound*f*1e9),
                            "unitary_norm_error_bound_exact_arithmetic": delta}
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    out = evaluate(base.read("smooth_inputs.json"))
    path = HERE / "smooth_results.json"
    if ap.parse_args().check:
        assert base.agrees(out, base.read(path))
        print("3789 finite-slew cyclic work and analytic truncation bounds reproduced")
    else:
        path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
