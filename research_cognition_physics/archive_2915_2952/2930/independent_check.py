"""Independent closed walks, dressing, switching tickets and generator identifiability."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
COUNTS = [2, 8, 12, 8, 2]
HOP = np.array([1, math.sqrt(1.5), math.sqrt(1.5), 1])
WIDTH = 5
METER = .015
TIME = 1500
TOLL = np.diag(np.tile(np.arange(-2, 3)/2, 3))


def source():
    # Resolve the exchange at the level of 32 physical, static address labels.
    weak = np.zeros(4)
    for site, multiplicity in enumerate(COUNTS):
        for _ in range(multiplicity):
            for edge in (site-1, site):
                if 0 <= edge < 4:
                    weak[edge] += .8/(2*sum(COUNTS))
    assert np.allclose(weak, [1/8, 1/4, 1/4, 1/8])
    return weak


def material(v, mode, scale=1):
    graph = np.zeros((15, 15), complex)
    a = source()*scale
    for row in range(3):
        for col in range(4):
            value = complex(HOP[col], a[col]) if row == 1 else HOP[col]
            if row == 1 and mode == "positive":
                value = abs(value)
            if row == 1 and mode == "inner_reversed" and col in (1, 2):
                value = value.conjugate()
            x = WIDTH*row + col
            graph[x+1, x] = value
            graph[x, x+1] = np.conj(value)
        if row < 2:
            for col in range(5):
                x = WIDTH*row + col
                graph[x+WIDTH, x] = graph[x, x+WIDTH] = v/math.sqrt(2)
    return graph


def target_states(v, mode, scale=1):
    # Follow the two eigenvectors from the real material at zero added weak vertex.
    _, initial = np.linalg.eigh(material(v, mode, 0))
    selected = initial[:, [0, 2]]
    min_overlap = 1.
    for strength in np.linspace(0, scale, 13)[1:]:
        levels, basis = np.linalg.eigh(material(v, mode, strength))
        overlaps = abs(selected.conj().T@basis)**2
        choice = np.argmax(overlaps, axis=1)
        assert len(set(choice)) == 2
        min_overlap = min(min_overlap, *overlaps[np.arange(2), choice])
        selected = basis[:, choice]
    return levels[choice[1]]-levels[choice[0]], selected.T, min_overlap


def meter(v, mode):
    h = material(v, mode)
    gap, (initial, target), overlap = target_states(v, mode)
    # Meter index is minor; energy of prepared meter is paid initially.
    free = np.kron(h, np.eye(2)) + np.kron(np.eye(15), np.diag([0, gap]))
    interaction = METER*np.kron(TOLL, [[0, 1], [1, 0]])
    levels, states = np.linalg.eigh(free+interaction)
    start = np.kron(initial, [0, 1])
    answer = np.kron(target, [1, 0])
    end = states@(np.exp(-1j*TIME*(levels-levels[0]))*(states.conj().T@start))
    bare_change = np.vdot(end, free@end).real - np.vdot(start, free@start).real
    work = -np.vdot(end, interaction@end).real
    assert abs(bare_change-work)<4e-13
    return dict(gap=float(gap), dipole=float(abs(np.vdot(target, TOLL@initial))),
                minimum_tracking_fidelity=float(overlap),
                joint_ticket=float(abs(np.vdot(answer, end))**2),
                supplied_switch_off_work=float(work), bare_change=float(bare_change))


def thermal(v):
    on = material(v, "flux")
    real = material(v, "positive")
    e = np.linalg.eigvalsh(on)
    f = np.linalg.eigvalsh(real)
    fourth = 8*v*v*np.sum(HOP*(np.hypot(HOP, source())-HOP))
    assert abs(f@f-e@e)<1e-13
    assert abs(sum(f**4-e**4)-fourth)<2e-12
    data = []
    heats = []
    for beta in [.5, 3.]:
        weights, norm_weights = np.exp(-beta*e), np.exp(-beta*f)
        zp, zf = sum(norm_weights), sum(weights)
        lower = beta**4*fourth/24
        assert zp-zf >= lower-4e-13
        up = float(f@norm_weights/zp)
        uf = float(e@weights/zf)
        heats.append([uf, up])
        data.append(dict(beta=beta, z_real_minus_flux=float(zp-zf),
                         exact_lower_bound_from_walk4=float(lower),
                         u_flux=uf, u_real=up))
    qf, qr = np.subtract(*heats)
    return dict(fourth_difference=float(fourth), samples=data, q_flux=float(qf),
                q_real=float(qr), heat_difference=float(qf-qr))


def pulse(h):
    w = (material(0, "flux") - material(0, "flux", 0))[5:10, 5:10]
    k, basis = np.linalg.eigh(w)
    opnorm = max(abs(k))
    success = (basis*np.sin(h*k))@basis.conj().T
    finite = h*w
    amplitude_bound = (h*opnorm)**3/6
    cp_bound = (h*opnorm)**4/3
    omega = np.eye(5).reshape(25)/math.sqrt(5)
    x = np.kron(success, np.eye(5))@omega
    y = np.kron(finite, np.eye(5))@omega
    delta = np.outer(x,x.conj())-np.outer(y,y.conj())
    distance = np.linalg.norm(delta, ord="nuc")
    assert np.linalg.norm(success-finite, 2) < amplitude_bound
    assert distance < cp_bound
    # A stroboscopic single-edge unitary is identical, including its phase.
    rate, alias = source()[0], source()[0]+2*math.pi
    at_clock = np.array([math.cos(rate), math.sin(rate)])
    alias_clock = np.array([math.cos(alias), math.sin(alias)])
    assert np.allclose(at_clock, alias_clock)
    constrained_rate = math.asin(math.sin(2*rate))/2
    assert constrained_rate == rate
    return dict(norm=float(opnorm), duration=h, rate_error_bound=float(amplitude_bound/h),
                success_branch_cp_bound=float(cp_bound), partner_trace_norm_example=float(distance),
                registered_outer_x=math.sin(2*rate), registered_outer_y=0,
                aliased_quarter_time_weights=[math.sin(rate/4)**2, math.sin(alias/4)**2])


def compute():
    runs = []
    for v in [.2, .3, .35]:
        signal = meter(v, "flux")
        null = meter(v, "positive")
        reversed_inner = meter(v, "inner_reversed")
        eps = 1e-4
        _, (g,f), _ = target_states(v, "flux", eps)
        measured_slope = abs(np.vdot(f, TOLL@g))/eps
        o, u = source()[:2]
        slope = (o+math.sqrt(6)*u)*v/(4*(1-4*v*v))
        assert abs(measured_slope-slope)<1e-8
        assert null["joint_ticket"]<1e-18 and signal["joint_ticket"]>.40
        runs.append(dict(vertical=v, analytic_abs_slope=slope, predicted=signal,
                         positive_control=null, unknown_inner_sign=reversed_inner))
    return dict(weak=source().tolist(), pulse=pulse(1/8), meter=runs,
                thermal=thermal(.3))


def compare(new, saved):
    if isinstance(new, dict):
        assert new.keys()==saved.keys()
        for key in new:
            compare(new[key], saved[key])
    elif isinstance(new, list):
        assert len(new)==len(saved)
        for x, y in zip(new, saved):
            compare(x, y)
    else:
        assert math.isclose(new, saved, rel_tol=3e-9, abs_tol=4e-11), (new, saved)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = p.parse_args()
    result = compute()
    path = HERE/"independent_results.json"
    if args.write:
        path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
    else:
        compare(result, json.loads(path.read_bytes()))
        print("2930 independent source, ports, work and heat verified")
