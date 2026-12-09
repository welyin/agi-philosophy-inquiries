"""Homogeneous expanding loaded flux sphere, fixed-particle-number second variations."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "independent_inputs.json").read_bytes())
LOG3 = math.log(3)


def sources(phi, log_scale, a, b):
    y = math.exp(-phi)
    potential = y * (1-y)**2 / 2
    derivative = -y * (1-y) * (1-3*y) / 2
    dil = math.exp(-3*log_scale) / 2
    left = a*dil*math.exp(-phi/2)
    right = b*dil*math.exp(phi/2)
    return potential, derivative, left, right


def evolve(a, b, dt):
    initial_h = math.sqrt((a+b)/6)
    # H is integrated from the spatial Einstein equation; check the separate time constraint.
    s = np.array([0., 0., 0., initial_h])
    def rhs(s):
        phi, v, log_scale, h = s
        _, grad, left, right = sources(phi, log_scale, a, b)
        return np.array([v, -3*h*v-grad+(left-right)/2, h, -(v*v+left+right)/2])
    crossing = None
    highest = 0.
    error = 0.
    for step in range(round(CFG["end_time"]/dt)):
        prev = s[0]
        k1 = rhs(s)
        k2 = rhs(s + dt*k1/2)
        k3 = rhs(s + dt*k2/2)
        k4 = rhs(s + dt*k3)
        s += dt*(k1+2*k2+2*k3+k4)/6
        phi, v, log_scale, h = s
        highest = max(highest, phi)
        if crossing is None and prev < LOG3 <= phi:
            crossing = (step + (LOG3-prev)/(phi-prev))*dt
        V, _, left, right = sources(phi, log_scale, a, b)
        error = max(error, abs(3*h*h-v*v/2-V-left-right))
    total = 3*s[3]**2
    return {"initial_loads": [a,b], "barrier_crossed_at": crossing,
            "max_phi": highest, "final_phi": s[0], "final_log_scale": s[2],
            "final_total_density": total, "max_Friedmann_residual": error,
            "trapped_by_monotone_energy": bool(s[0]<LOG3 and total < 2/27)}


def close(x, y):
    if x is None or y is None:
        return x is None and y is None
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(close(x[k], y[k]) for k in x)
    if isinstance(x, list):
        return len(x) == len(y) and all(close(a,b) for a,b in zip(x,y))
    return math.isclose(x, y, rel_tol=2e-8, abs_tol=1e-12)


def run():
    critical_y = (6+math.sqrt(21))/15
    static_limit = 2*math.sqrt(critical_y)*(1-critical_y)*(3*critical_y-1)
    cases = []
    for a,b in CFG["loads"]:
        coarse, fine = (evolve(a,b,dt) for dt in CFG["time_steps"])
        assert coarse["trapped_by_monotone_energy"] == fine["trapped_by_monotone_energy"]
        assert abs(coarse["final_phi"]-fine["final_phi"]) < .0002
        if fine["barrier_crossed_at"] is not None:
            assert abs(coarse["barrier_crossed_at"]-fine["barrier_crossed_at"]) < .0002
        assert fine["max_Friedmann_residual"] < 2e-6
        cases.append(fine)
    loads = []
    d = CFG["balanced_energy_over_v0"]
    for gamma in CFG["lorentz_factors"]:
        w = 1/gamma**2
        ratio = 1 + d*(2*w-w*w)/8
        def potential(phi):
            y = math.exp(-phi)
            gas = sum(math.sqrt(gamma**2-1 + math.exp(sign*phi)) for sign in [-1,1])
            return y*(1-y)**2/2 + d*gas/(4*gamma)
        h = .0001
        curv = (potential(h)+potential(-h)-2*potential(0))/h**2
        assert abs(curv-ratio) < 2e-7
        loads.append({"gamma":gamma,"loaded_mass_squared_over_vacuum":ratio})
    return {"critical_y":critical_y,"frozen_A_density_over_v0":static_limit,
            "expanding_solutions":cases,"balanced_moving_gas":loads}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    path = HERE/"independent_results.json"
    result = run()
    if ap.parse_args().check:
        assert close(result,json.loads(path.read_bytes()))
        print("3535 loaded sphere, barrier and expanding source balance verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
