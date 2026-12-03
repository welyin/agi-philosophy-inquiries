"""A resonant isocaloric doublet and forward/reverse source tomography."""
import argparse
import hashlib
import importlib.util
import itertools
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np


HERE = Path(__file__).resolve().parent
PAULI = (np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]))
I2 = np.eye(2)


def read(path):
    return json.loads((HERE/path).read_bytes())


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, HERE/path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rounded(x):
    val = round(float(x), 7)
    return val if val else 0.


def unitary(h, t):
    e, u = np.linalg.eigh(h)
    return (u*np.exp(-1j*t*e)) @ u.conj().T


def tensor(ops):
    out = np.array([[1.]])
    for op in ops:
        out = np.kron(out, op)
    return out


def at_site(op, i):
    return tensor([op if j == i else I2 for j in range(4)])


def actual_contact(cfg):
    packet = load_module("packet_2319", cfg["packet_code"])
    clock = load_module("clock_2320", cfg["clock_code"])
    knobs, dwell = read(cfg["clock_settings"]), read(cfg["dwell_settings"])
    c = packet.helmert()
    edges, projectors = packet.check_exchange(packet.four_packet_code(c), c)
    length = knobs["leaf_steps_per_arm"]
    lap = clock.clock_graph(length, len(edges))
    h, _, _, _ = clock.assemble(cfg["inventory"], knobs["illustrative_clock_hopping_in_Delta"],
                                lap, c, edges, [2*p-np.eye(3) for p in projectors], dwell)
    energies, eig = np.linalg.eigh(h)
    splitting = energies[2]-energies[0]
    bare = np.repeat(energies, 2) + np.tile([0, splitting], len(energies))
    # The bare energy is exactly degenerate on (top, empty) and (bottom, full).
    start, end = 2*2, 1
    assert abs(bare[start]-bare[end]) < 1e-13
    margin = min(abs(np.delete(bare-bare[start], [start, end])))
    strengths = [abs(eig[:3, 0] @ p @ eig[:3, 2]) for p in projectors]
    best = int(np.argmax(strengths))
    f = eig[:3].T @ projectors[best] @ eig[:3]
    g = cfg["storage_coupling_in_delta"]
    full = np.diag(bare-bare[start]) + g*np.kron(f, PAULI[0])
    time = np.pi/(2*g*strengths[best])
    levels, basis = np.linalg.eigh(full)
    def evolved_columns(duration):
        return basis @ (np.exp(-1j*duration*levels)[:, None]*basis[[start, end]].T)
    columns = evolved_columns(time)
    small = columns[[start, end]]
    transfer = abs(small[1, 0])**2
    lost = np.eye(2)-small.conj().T@small
    half = evolved_columns(time/2)
    expected = np.array([1, -1j*np.sign(f[0, 2])])/np.sqrt(2)
    half_fidelity = abs(expected.conj()@half[[start, end], 0])**2
    transfer_defect_limit = 2e-9
    assert margin > g and 0 <= 1-transfer < transfer_defect_limit
    assert half_fidelity > .9999
    # A finite grid is not used to infer the transfer: this is the full
    # constant-pulse exponential including both storage-raising and lowering.
    return {"inventory": cfg["inventory"], "lowest_dressed_levels": list(map(rounded, energies[:3])),
            "resonant_storage_gap": rounded(splitting), "distance_to_other_bare_states": rounded(margin),
            "pair_one_based": [i+1 for i in edges[best]],
            "absolute_root_matrix_element": rounded(strengths[best]),
            "pulse_time": round(float(time), 4),
            "computed_transfer_infidelity_below": transfer_defect_limit,
            "half_pulse_preparation_infidelity": float(f"{1-half_fidelity:.2g}"),
            "largest_leakage_over_doublet": float(f"{np.linalg.eigvalsh(lost).max():.2g}"),
            "peak_contact_norm_bound": g}


def operated_source(cfg):
    layout = read(cfg["source_geometry"])
    R = cfg["read_radius_over_d"]
    assert layout["directions_at_fixed_radius"] == ["+x", "-x", "+y", "-y"] and R > 1
    locations = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
    kernels = np.array([1/np.linalg.norm(locations-a, axis=1) for a in ([0, R], [R, 0])])
    contrast = kernels[1]-kernels[0]
    pattern = np.array([1, 1, -1, -1])
    alpha = np.array(cfg["source_components_in_model_energy_units"])
    response = sum(a*p for a, p in zip(alpha, PAULI))
    common = .04*at_site(PAULI[0], 1) + .02*tensor([PAULI[2], I2, PAULI[0], I2])
    hs = [common+sum(w*at_site(response, i) for i, w in enumerate(row)) for row in kernels]
    # Extra interactions can depend jointly on three sources.
    triad = tensor([I2, PAULI[1], PAULI[1], PAULI[1]])
    hs[1] += cfg["example_common_three_site_term"]*triad
    sign_rows = np.array(list(itertools.product((-1, 1), repeat=4)))
    t = cfg["ramsey_hold_in_model_time_units"]
    echoes = [unitary(hs[0], tau).conj().T @ unitary(hs[1], tau) for tau in (t, 2*t)]
    third_derivative = (sum(np.linalg.norm(h, 2) for h in hs))**3
    finite_bound = third_derivative*t*t/3
    rows, errors = [], []
    for axis, sigma in enumerate(PAULI):
        prepared = [tensor([(I2+v*sigma)/2 for v in signs]) for signs in sign_rows]
        f = np.array([np.trace(rho@(hs[1]-hs[0])).real for rho in prepared])
        def measured(rho):
            y1, y2 = [-np.trace(rho@u).imag for u in echoes]
            return (4*y1-y2)/(2*t)
        est = np.array([measured(rho) for rho in prepared])
        errors.append(max(abs(est-f)))
        first = sign_rows.T @ f / 16
        np.testing.assert_allclose(first, alpha[axis]*contrast, atol=1e-12)
        # Probe fixed on each arm in turn. Random independent spectators
        # erase every multi-site term from this local precession slope.
        tangent = PAULI[(axis+1)%3]
        readout_axis = PAULI[(axis+2)%3]
        local = []
        for i in range(4):
            rho = tensor([(I2+tangent)/2 if j == i else I2/2 for j in range(4)])
            b = at_site(readout_axis, i)
            slopes = [np.trace(rho @ (1j*(h@b-b@h))).real for h in hs]
            local.append((slopes[1]-slopes[0])/2)
        np.testing.assert_allclose(local, first, atol=1e-12)
        def locate(signs):
            return np.flatnonzero(np.all(sign_rows == signs, axis=1)).item()
        odd = (f[locate(pattern)]-f[locate(-pattern)])/2
        mask = np.prod(sign_rows[:, 1:], axis=1)
        triple = np.mean(mask*f)
        balanced = np.sum(sign_rows, axis=1) == 0
        np.testing.assert_array_equal(sign_rows[balanced, 0], mask[balanced])
        rows.append({"axis": "XYZ"[axis], "single_site_walsh": list(map(rounded, first)),
                     "passive_precession_over_two": list(map(rounded, local)),
                     "balanced_odd_contrast": rounded(odd), "one_site_contribution": rounded(pattern@first),
                     "three_site_walsh_234": rounded(triple)})
    assert max(errors) <= finite_bound
    return {"geometry_contrast": list(map(rounded, contrast)), "rows": rows,
            "two_hold_single_raw_slope_max_abs_error": rounded(max(errors)),
            "two_hold_single_raw_slope_error_bound": rounded(finite_bound),
            "physical_gravity_measurement": False}


def calculate():
    cfg = read("inputs.json")
    return {"round": 2322, "resonant_contact": actual_contact(cfg), "forward_reverse": operated_source(cfg)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    contents = (json.dumps(calculate(), indent=2, allow_nan=False)+"\n").encode()
    dest = HERE/"results.json"
    if parser.parse_args().check:
        if contents != dest.read_bytes():
            raise SystemExit("2322 result mismatch")
    else:
        with dest.open("xb") as f:
            f.write(contents)
    print("2322", hashlib.sha256(contents).hexdigest()[:12])
