"""Electron/hole transport and coherent pair conversion on four explicit bridges."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
M = np.array(P["internal_dimer_exchanges"], float)
T = np.array(P["zero_energy_link_amplitudes"], float)
R = P["end_arm_ratio_A_over_B"]
WA = np.sqrt(M*T*R)
WB = np.sqrt(M*T/R)
MU = P["mu_relative_to_symmetric_center"]
F = np.eye(3)
F[0, 1] = P["lab_shear_Fxy"]
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1., -1.])
U = [I2, 1j*X, 1j*Y, 1j*Z]
GAMMA = np.array([1, -1] + [-1, 1]*4)
PAIR = np.kron(np.diag(GAMMA), 1j*Y)


def site(i):
    return slice(2*i, 2*i+2)


def hamiltonian(q, bias=0., leak=0.):
    k = F.T @ q
    angles = np.r_[0., k]
    h = np.zeros((20, 20), complex)
    for l, phase in enumerate(angles):
        u, v = 2+2*l, 3+2*l
        h[site(u), site(0)] = WA[l] * np.exp(-1j*phase) * I2
        h[site(v), site(u)] = M[l] * I2
        h[site(1), site(v)] = WB[l] * U[l]
    h += h.conj().T
    h[site(6), site(6)] += bias * I2
    h[site(0), site(0)] += 2*leak * np.sin(k[1]) * Y
    return h


def at(q, bias=0., leak=0.):
    # Hole of physical momentum q is an occupied electron removed at -q.
    ce, cu = np.linalg.eigh(hamiltonian(q, bias, leak))
    ve, vv = np.linalg.eigh(hamiltonian(-q, bias, leak))
    return ce[10:12]-MU, MU-ve[8:10][::-1], cu[:, 10:12], vv[:, 8:10][:, ::-1]


def conedata(bias=0., leak=0.):
    n = np.array(P["lab_oblique_normal"], float)
    n /= np.linalg.norm(n)
    def lines(q):
        e, h, _, _ = at(q, bias, leak)
        return np.array([e, h])
    def half_slope(direction):
        # Richardson extrapolation of split widths; each finite evaluation uses all 20 orbitals.
        def div(step):
            return np.diff(lines(direction*step), axis=1)[:, 0] / (2*step)
        return (4*div(.0001)-div(.0002))/3
    rest = lines(np.zeros(3))[:, 0]
    speed = np.array([half_slope(v) for v in [*np.eye(3), n]]).T
    # Reconstruct Gram matrices from 3 axis and 3 bisector experiments.
    metric = np.array([np.diag(row[:3]**2) for row in speed])
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        square = half_slope((np.eye(3)[i]+np.eye(3)[j])/np.sqrt(2))**2
        mixed = square - (metric[:, i, i]+metric[:, j, j])/2
        metric[:, i, j] = metric[:, j, i] = mixed
    assert np.min(np.linalg.eigvalsh(metric)) > 0.
    oblique = np.sqrt(np.einsum("i,sij,j->s", n, metric, n))
    assert np.max(abs(oblique-speed[:, 3])) < 2e-9
    group = (metric @ n) / oblique[:, None]
    ratio = speed[0, 1] * speed[1, 2] / (speed[0, 2] * speed[1, 1])
    series = []
    for q in P["lab_wave_numbers"]:
        e, h, ev, hv = at(q*n, bias, leak)
        partner = PAIR @ hv[:, 1].conj()
        amps = (ev[:, 1].conj()*partner).reshape(10, 2).sum(axis=1)
        total = abs(amps.sum())**2
        if not (bias or leak):
            assert abs(total-1) < 2e-12
            assert np.max(abs(e+2*MU-h)) < 2e-13
        # Upper excitation branch at finite |q|; below/above denote the two members of each cone.
        series.append(dict(q=q, electron=e.tolist(), hole=h.tolist(),
                           hole_minus_electron_minus_rest_offset=(h-e-rest[1]+rest[0]).tolist(),
                           coherent_pair_overlap_upper=float(total),
                           node_only_transition_weight=float(abs(amps[:2].sum())**2),
                           upper_electron_physical_port_weights=(abs(ev[:, 1])**2).reshape(10,2).sum(axis=1).tolist()))
    return dict(node_costs_e_h=rest.tolist(), speed_axes_then_oblique=speed.tolist(),
                metric_e_h=metric.tolist(), oblique_group_e_h=group.tolist(),
                yz_direction_double_ratio=float(ratio), oblique_lines=series)


def uniform_gap_bound(bias=0., leak=0.):
    # Factor H at E=0 as two unit triangular shears around (Schur complement, dimers).
    min_dimer = min(min(M), (np.sqrt(bias**2+4*M[2]**2)-abs(bias))/2)
    endpoint_margin = T[0]-sum(T[1:]) - abs(bias)*(WB[2]/M[2])**2 - 2*abs(leak)
    assert endpoint_margin > 0
    coupling_norm = max(np.linalg.norm(WA), np.linalg.norm(WB))
    bound = min(min_dimer, endpoint_margin)/(1+coupling_norm/min_dimer)**2
    assert bound > MU
    return float(bound)


def bandwidth_scan():
    mesh = np.linspace(-np.pi, np.pi, P["brillouin_grid_each_axis"], endpoint=False)
    branches = []
    for kx in mesh:
        for ky in mesh:
            for kz in mesh:
                q = np.linalg.solve(F.T, [kx, ky, kz])
                en = np.linalg.eigvalsh(hamiltonian(q))
                branches.append(en[10:12]-MU)
    arr = np.array(branches)
    return dict(grid_intervals_each_axis=P["brillouin_grid_each_axis"],
                sampled_lower_electron_band_extrema=[arr[:,0].min(), arr[:,0].max()],
                sampled_upper_electron_band_extrema=[arr[:,1].min(), arr[:,1].max()],
                operator_norm_bound=max(M)+max(np.linalg.norm(WA),np.linalg.norm(WB)))


def compute():
    n = np.array(P["lab_oblique_normal"], float)
    q = .12*n/np.linalg.norm(n)
    bias = P["bridge_y_u_energy_control"]
    leak = P["A_to_A_y_imaginary_spin_hop_control"]
    cases = {}
    for name, b, t in [("balanced", 0., 0.), ("bridge_y_bias", bias, 0.),
                        ("same_sublattice_leak", 0., leak)]:
        case = conedata(b, t)
        kernel = hamiltonian(q, b, t) @ PAIR + PAIR @ hamiltonian(-q, b, t).T
        case["pair_commutator_spectral_norm_at_q012"] = float(np.linalg.norm(kernel, 2))
        case["uniform_gap_from_zero_lower_bound"] = uniform_gap_bound(b, t)
        cases[name] = case
    assert cases["balanced"]["pair_commutator_spectral_norm_at_q012"] < 1e-13
    assert abs(cases["bridge_y_bias"]["pair_commutator_spectral_norm_at_q012"]-2*bias) < 1e-12
    assert abs(cases["same_sublattice_leak"]["yz_direction_double_ratio"]-1) > .05
    assert np.allclose(cases["balanced"]["node_costs_e_h"], cases["same_sublattice_leak"]["node_costs_e_h"])
    assert abs(cases["balanced"]["yz_direction_double_ratio"]-1)<2e-9
    cases["reference_bandwidth"] = bandwidth_scan()
    return cases


def compare(old, new):
    if isinstance(new, dict):
        assert old.keys() == new.keys()
        for key in new:
            compare(old[key], new[key])
    elif isinstance(new, list):
        assert len(old) == len(new)
        for x, y in zip(old, new):
            compare(x, y)
    else:
        assert math.isclose(old, new, abs_tol=1e-8, rel_tol=1e-7), (old, new)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    output = compute()
    file = HERE/"results.json"
    if args.check:
        compare(json.loads(file.read_text(encoding="utf8")), output)
        print("3379 OK")
    else:
        file.write_text(json.dumps(output, indent=2, allow_nan=False)+"\n", encoding="utf8")
