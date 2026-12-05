"""Rejoin the actual birth code after two real paths on a gauge-invariant ring."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())
ANGLE = math.pi / 6


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), 12) or 0.0
    return x


def phasor(z):
    return [z.real, z.imag]


def tree():
    children = runpy.run_path(str(HERE / CFG["fill"]))["children"]
    assert children(0, 0) == (1, 1) and children(1, 0) == (3, 2)
    source = runpy.run_path(str(HERE / CFG["birth"]))
    birth, _ = source["original"]()
    code = np.kron(birth, np.eye(2)) @ birth
    basis = {s: np.array([1, 1j*s])/math.sqrt(2) for s in (1, -1)}
    for s, v in basis.items():
        out = np.kron(v, np.kron(basis[-s], basis[-s]))
        assert abs(abs(np.vdot(out, code @ v))-1) < 1e-12
        np.testing.assert_allclose(source["Y"] @ v, s*v, atol=1e-12)
    np.testing.assert_allclose(code.conj().T @ code, np.eye(2), atol=1e-12)
    return code, basis


def itinerary(n, s, direction):
    capacity = CFG["link_reserve_in_electric_units"]
    fields = [n, n]
    batteries = [capacity-n*n]*2
    forward = [(0, 1), (1, 1)] if direction == 1 else [(1, -1), (0, -1)]
    hops = forward + [(edge, -step) for edge, step in reversed(forward)]
    spends = []
    middle = None
    for count, (edge, step) in enumerate(hops, 1):
        old = fields[edge]
        fields[edge] += step*s
        spent = fields[edge]**2-old**2
        batteries[edge] -= spent
        spends.append(spent)
        assert min(batteries) >= 0
        assert all(b+f*f == capacity for b, f in zip(batteries, fields))
        physical = [-s, s] if count % 2 else [0, 0]
        assert [fields[1]-fields[0], fields[0]-fields[1]] == physical
        if count == 2:
            middle = fields[0]
            assert fields == [n+direction*s]*2
    assert fields == [n, n] and batteries == [capacity-n*n]*2
    return middle, spends


def histories(n, s, direction, energy):
    midway, _ = itinerary(n, s, direction)
    early = energy(n, -s)
    late = energy(midway, -s)
    recovery = CFG["shared_restoration_times"]*early
    a = cmath.exp(-1j*ANGLE*(early+recovery))
    b = cmath.exp(-1j*ANGLE*(late+recovery))
    return a, b


def rejoin(code, basis, phase_by_sign):
    # Act on the true C B A code; inverse both births before probing the root.
    op = np.zeros((8, 8), complex)
    for s, phase in phase_by_sign.items():
        line = code @ basis[s]
        op += phase*np.outer(line, line.conj())
    return code.conj().T @ op @ code


def run():
    code, basis = tree()
    sites = CFG["source_fluxes"]
    slope = CFG["linear_splitting_half_slope_in_u"]
    old_triangle = runpy.run_path(str(HERE / CFG["old_three_edge_loop"]))["loop"]
    largest = 0
    for n in sites:
        for s in (1, -1):
            for orientation in (1, -1):
                next_n, spends = itinerary(n, s, orientation)
                assert old_triangle(n, s*orientation, 4, 1) == next_n
                largest = max(largest, max(map(abs, spends)))

    examples = {}
    for midpoint in CFG["midpoint_slopes_in_u"]:
        energy = lambda n, sigma: n*(midpoint+slope*sigma)
        branches = {}
        for orient in (1, -1):
            vis = []
            fidelities = []
            for n in sites:
                pair = {s: histories(n, s, orient, energy) for s in (1, -1)}
                early = rejoin(code, basis, {s: z[0] for s, z in pair.items()})
                late = rejoin(code, basis, {s: z[1] for s, z in pair.items()})
                np.testing.assert_allclose(early, np.eye(2), atol=1e-12)
                # Trace overlaps give normalized Choi/Bell overlaps with old partner.
                vis.append(np.trace(early.conj().T @ late)/2)
                fidelities.append(abs(np.trace(late)/2)**2)
                for s in (1, -1):
                    observed = pair[s][0].conjugate()*pair[s][1]
                    expected = cmath.exp(1j*ANGLE*orient*(slope-midpoint*s))
                    assert abs(observed-expected) < 3e-14
            assert np.ptp(fidelities) < 1e-12 and max(abs(z-vis[0]) for z in vis) < 1e-12
            z = vis[0]
            f = fidelities[0]
            branches[str(orient)] = {
                "signed_vis_s_plus_minus_at_n0": [
                    phasor(histories(0, s, orient, energy)[1]) for s in (1, -1)],
                "bell_input_path_visibility": phasor(z),
                "path_Xplus_Yplus": [(1+z.real)/2, (1+z.imag)/2],
                "Bell_overlap_middle_history": f,
                "Bell_overlap_path_unread": (1+f)/2}
        examples[str(midpoint)] = branches

    def nonlinear(n, sigma):
        return n*n+sigma*(2*n+n*n)
    crossed = []
    for n in sites[:-1]:
        def vis(k, s):
            a, b = histories(k, s, 1, nonlinear)
            return a.conjugate()*b
        gap = lambda k: nonlinear(k, 1)-nonlinear(k, -1)
        product = vis(n, 1)*vis(n+1, -1)
        phi = ANGLE*(gap(n+1)-gap(n))
        assert abs(product-cmath.exp(1j*phi)) < 3e-14
        crossed.append({"n": n, "gap_difference_u": gap(n+1)-gap(n),
                        "crossed_visibility": phasor(product)})
    probes = [rejoin(code, basis, {s: float(s == k) for s in (1, -1)})
              for k in (1, -1)]
    dephased = sum(abs(np.trace(K)/2)**2 for K in probes)
    assert abs(dephased-.5) < 1e-12
    eps = CFG["complex_visibility_error_budget"]
    angle_err = CFG["gap_phase_error_rad"]
    return clean({"original_physical_roles": ["C", "B", "A"],
                  "conditional_A_first_probability": "1/2 at fair root",
                  "largest_one_link_hop_work_in_electric_units": largest,
                  "max_abs_extra_contact_energy_in_u": 2*(3+slope),
                  "scheduled_clock_windows_in_t_including_inactive": 2+CFG["shared_restoration_times"],
                  "per_history_active_contact_in_t": 1+CFG["shared_restoration_times"],
                  "linear_midpoint_examples": examples, "nonlinear_crossed_tests": crossed,
                  "opposite_orientation_Yplus_difference_at_midpoint_zero": math.sqrt(3)/2,
                  "linear_crossed_phase_rad": 2*slope*ANGLE,
                  "product_test_tolerance": 2*eps+eps**2+2*math.sin(angle_err/2),
                  "Bell_overlap_unreturned_degenerate_sign_page": dephased})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = run()
    body = json.dumps(data, ensure_ascii=False, indent=2)+"\n"
    target = HERE / "results.json"
    if args.check:
        if json.loads(target.read_bytes()) != data:
            raise SystemExit("stored result differs")
    else:
        target.write_text(body, encoding="utf-8")
    print("2005", hashlib.sha256(body.encode()).hexdigest()[:12])
