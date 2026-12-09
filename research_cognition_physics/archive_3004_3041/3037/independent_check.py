"""Independent six-coordinate Coulomb flow, Weyl polygon, and one-pulse COM audit."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
J = np.block([[np.zeros((6, 6)), np.eye(6)], [-np.eye(6), np.zeros((6, 6))]])


def initial(prior):
    z, u = prior["coordinates_initial"]
    arr = np.zeros((12, 17))
    arr[:6, 0] = [-z, 0, z, u, -2*u, u]
    arr[:, 1:13] = np.eye(12)
    return arr


def advance(state, start, steps, dt, prior, drive):
    az, ay, q = [prior[k] for k in ("dc_z", "dc_y", "q_radial")]
    def rhs(t, mat):
        trap = np.repeat([az, ay - 2*q*np.cos(2*t)], 3)
        xy = mat[:6, 0].reshape(2, 3).T
        acc = (-trap * mat[:6, 0]).reshape(2, 3).T.copy()
        jac = -np.diag(trap)
        for i, j in [(0, 1), (0, 2), (1, 2)]:
            delta = xy[i] - xy[j]
            rsq = delta @ delta
            factor = az * rsq**(-1.5)
            acc[i] += factor * delta
            acc[j] -= factor * delta
            deriv = factor * (np.eye(2) - 3*np.outer(delta, delta)/rsq)
            ii, jj = [i, i+3], [j, j+3]
            for rows, cols, sign in ((ii, ii, 1), (jj, jj, 1), (ii, jj, -1), (jj, ii, -1)):
                jac[np.ix_(rows, cols)] += sign*deriv
        out = np.empty_like(mat)
        out[:6] = mat[6:]
        out[6:, 0] = acc.T.ravel()
        out[6:, 1:16] = jac @ mat[:6, 1:16]
        out[9:, 13:16] += drive * np.eye(3)
        out[:6, 16] = mat[:6, 0]
        out[6:, 16] = 0.
        return out
    for i in range(steps):
        t = start + i*dt
        k = rhs(t, state)
        a = rhs(t + dt/2, state + k*dt/2)
        b = rhs(t + dt/2, state + a*dt/2)
        c = rhs(t + dt, state + b*dt)
        state = state + dt*(k + 2*a + 2*b + c)/6
    return state


def pulse_geometry(prior, cfg, mesh, rf_phase):
    dt = np.pi/mesh
    start = np.pi*rf_phase
    arr = initial(prior)
    if rf_phase:
        arr = advance(arr, 0, round(rf_phase*mesh), dt, prior, 0.)
        arr[:, 1:13] = np.eye(12)
        arr[:, 16] = 0.
    width = cfg["width_fraction"] * np.pi
    active = round(mesh * cfg["width_fraction"])
    end = advance(arr, start, active, dt, prior, 1/width)
    v = np.linalg.solve(end[:, 1:13], end[:, 13:16])
    com = [end[3:6, 13].sum()/math.sqrt(3), end[9:, 13].sum()/math.sqrt(3)]
    cycle_end = advance(end, start + width, mesh-active, dt, prior, 0.)
    M = cycle_end[:, 1:13]
    assert np.max(abs(M.T @ J @ M - J)) < 2e-9
    assert np.linalg.norm(cycle_end[:, 0] - arr[:, 0]) < 1e-7
    eig, vec = np.linalg.eig(M)
    positive = np.nonzero(np.angle(eig) > 0)[0]
    positive = positive[np.argsort(np.angle(eig[positive]))]
    z = vec[:, positive]
    norms = np.diag(z.real.T @ J @ z.imag)
    assert min(norms) > 0
    G = np.column_stack((z.real / np.sqrt(norms), z.imag / np.sqrt(norms)))
    assert np.linalg.norm(G.T @ J @ G - J) < 2e-7
    return M, v, np.angle(eig[positive]), np.linalg.solve(G, np.eye(12)), np.array(com), end[3:6, 16]/width


def table(prior, cfg, mesh):
    out = {}
    a = None
    for phase in cfg["rf_phase_in_periods"]:
        M, v, theta, to_float, com, mean_y = pulse_geometry(prior, cfg, mesh, phase)
        count = cfg["pulse_count_each"]
        stride = cfg["periods_between_same_source"]
        delay = cfg["second_source_delay_periods"]
        if a is None:
            weights = np.poly(np.exp(1j * stride * np.r_[theta, -theta])).real
            weights /= np.max(abs(weights))
            a = cfg["force_impulse"] * weights
        for site in (1, 2):
            events = []
            for k in range(count):
                for st, t in [(0, stride*k), (site, stride*k + delay)]:
                    kick = np.linalg.matrix_power(M, -t) @ v[:, st]
                    events.append((st, a[k], kick))
            angle = 0.
            for j, (tag, ampl, kick) in enumerate(events):
                angle -= sum(.5*ampl*h*(kick @ J @ y) for other, h, y in events[:j] if other != tag)
            closure = [np.linalg.norm(to_float @ sum(h*y for tag, h, y in events if tag == s))
                       for s in (0, site)]
            size_a, size_b = np.linalg.norm(to_float @ v[:, [0, site]], axis=0)
            eps = 1.e-5
            tail = count * eps * (size_a + size_b)
            angle_error = size_a * size_b * (sum(abs(a))*count*eps + (count*eps)**2/2)
            quanta_budget = 4.
            trace_bound = tail*math.sqrt(2*quanta_budget+6) + angle_error
            mass = 40 * 1.66053906660e-27
            length_coulomb = (2.307077552e-28 / (mass*(2*np.pi*1238.e3)**2))**(1/3)
            length_recoil = math.sqrt(2*1.054571817e-34 / (mass * 2*np.pi*35070.e3))
            raw_phase = sum(a) * mean_y[[0,site]] * length_coulomb / length_recoil
            out[f"phase{phase}_site{site}"] = {
                "cross_phase": angle, "spin_yz": -math.sin(2*angle),
                "per_source_numerical_closure": closure, "unit_kick_floquet_norms": [size_a,size_b],
                "sum_absolute_source_areas": sum(abs(a)), "end_tail_bound": tail,
                "entangling_phase_error_bound": angle_error, "partner_trace_distance_bound": trace_bound,
                "extra_quanta_bound_for_centred_vacuum": tail**2/2,
                "bare_position_coupling_phase_not_referenced": raw_phase.tolist(),
                "number_weight_signed_sum": sum(a),
                "single_pulse_com_at_nominal_area": (cfg["force_impulse"] * com).tolist()}
    return out


def evaluate():
    cfg = json.loads((HERE / "inputs.json").read_bytes())
    prior = json.loads((HERE.parent / "3036" / "results.json").read_bytes())["nominal"]
    low = table(prior, cfg, 120)
    high = table(prior, cfg, 240)
    mesh_change = max(abs(high[k]["cross_phase"]-low[k]["cross_phase"]) for k in low)
    assert mesh_change < 2e-6
    first, other = high["phase0_site2"], high["phase0.5_site2"]
    gain = first["cross_phase"] / other["cross_phase"]
    single = np.array(other["single_pulse_com_at_nominal_area"])
    return {"resolved_parameters": {"mesh_per_period": 240, "absolute_error_each_impulse": 1e-5,
            "total_initial_floquet_quanta_bound": 4, "one_pulse_com_momentum_error": .002},
            "max_phase_difference_120_240": mesh_change, "gates": high,
            "competing_gain_at_half_period": gain,
            "single_pulse_com_at_half_period_competitor": (gain*single).tolist(),
            "momentum_difference": (1-gain)*single[1],
            "gap_after_two_momentum_readers": (1-gain)*single[1] - .004}


def match(x, y):
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(match(v, y[k]) for k, v in x.items())
    if isinstance(x, list):
        return len(x) == len(y) and all(match(a,b) for a,b in zip(x,y))
    return np.isclose(x,y,rtol=2e-7,atol=2e-10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    ver = parser.add_mutually_exclusive_group(required=True)
    ver.add_argument("--write", action="store_true")
    ver.add_argument("--check", action="store_true")
    args = parser.parse_args()
    ans = evaluate()
    path = HERE / "independent_results.json"
    if args.write:
        path.write_text(json.dumps(ans,indent=2)+"\n",encoding="utf-8")
    elif not match(ans,json.loads(path.read_bytes())):
        raise AssertionError("3037 independent result mismatch")
    print("3037 independent OK")
