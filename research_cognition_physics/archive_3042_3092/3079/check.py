"""Independent matrix constructions for switched quantum links with internal labels."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def weyl(d):
    phase = np.exp(2j * np.pi / d)
    labels = np.arange(d)
    return (np.eye(d, dtype=complex), np.roll(np.eye(d), 1, axis=0),
            np.diag(phase ** labels),
            phase ** np.outer(labels, labels) / np.sqrt(d))


def evol(hamiltonian, time):
    energies, vectors = np.linalg.eigh(hamiltonian)
    return (vectors * np.exp(-1j * time * energies)) @ vectors.conj().T


def pulse_readouts(u0, u1, v, ta, tb, config):
    # Blocks A0,B0,A1,B1. Positive and negative projection outputs are measured separately.
    zero = np.zeros_like(u0)
    h = np.block([[zero,u0,zero,zero], [u0.conj().T,zero,-v.conj().T,zero],
                  [zero,-v,zero,u1], [zero,zero,u1.conj().T,zero]])
    def modulate(values):
        f = np.repeat(values, 2 * len(u0))
        return (h * f[:, None] + h * f[None, :]) / 2
    hf = modulate(config["rate_f"])
    hg = modulate(config["rate_g"])
    directed = hf @ hg - hg @ hf
    rows = []
    for channel, transport in enumerate((ta, tb)):
        initial = np.zeros(len(h), complex)
        initial[3 * channel] = 1
        arrival = np.zeros_like(initial)
        arrival[6 + 3 * channel:9 + 3 * channel] = transport.conj().T[:, 0]
        plus, minus = ((initial + sign * arrival) / np.sqrt(2) for sign in (1, -1))
        analytic = [float(2 * (np.vdot(initial, eigen) *
                          np.vdot(eigen, directed @ initial)).real) for eigen in (plus, minus)]
        window = []
        for time in config["tau"]:
            uf, ug = evol(hf, time), evol(hg, time)
            fg, gf = ug @ uf @ initial, uf @ ug @ initial
            window.append([float((abs(np.vdot(eigen, fg)) ** 2 -
                                  abs(np.vdot(eigen, gf)) ** 2) / time ** 2)
                           for eigen in (plus, minus)])
        rows.append(dict(small_time_plus_minus=analytic, finite_time_plus_minus=window))
    return rows


def run():
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    eye, x, z, f = weyl(3)
    gates = dict(I=eye, X=x, Z=z, F=f, FX=f@x)
    scale = cfg["cell_amplitudes"]
    frames = [gates[name] for name in cfg["cell_frames"]]
    cells = [s * t for s, t in zip(scale, frames)]
    b_links, a_links, edge_data = [], [], []
    for index, edge in enumerate(cfg["edges"]):
        j, k = edge["j"], edge["k"]
        amplitude = edge["bond"]
        gb = gates[edge["B"]]
        ga = frames[j] @ gb @ frames[k].conj().T
        vdag = amplitude * gb @ frames[k].conj().T
        a, b = cells[j] @ vdag, vdag @ cells[k]
        a_links.append(a)
        b_links.append(b)
        assert np.allclose(a, amplitude * scale[j] * ga)
        assert np.allclose(b, amplitude * scale[k] * gb)
        assert np.allclose(cells[j] @ b, a @ cells[k])
        edge_data.append(dict(a=float(np.linalg.norm(a[:, 0])), b=float(np.linalg.norm(b[:, 0]))))
        if index == 0:
            pulse = pulse_readouts(cells[j], cells[k], vdag.conj().T, ga, gb, cfg)
    def loop(links, indices):
        result = eye.copy()
        for idx in indices:
            result = result @ links[idx]
        return result
    rings = [loop(b_links, indices) for indices in cfg["triangle_edges"]]
    for indices, gate in zip(cfg["triangle_edges"], (x, z)):
        b = loop(b_links, indices)
        a = loop(a_links, indices)
        assert np.allclose(a, b) and np.allclose(b / np.linalg.norm(b[:, 0]), gate)
    order_zero, order_one = rings[0] @ rings[1], rings[1] @ rings[0]
    cross = order_zero.conj().T @ order_one
    success = np.linalg.norm(order_zero[:, 0]) ** 2
    relative = np.trace(cross) / (3 * success)
    assert np.allclose(cross, success * relative * eye)
    d = np.diag(cfg["counterexample_singular_values"])
    vscale = cfg["counterexample_horizontal_amplitude"]
    single_loop = vscale * d @ z @ np.linalg.inv(d)
    leaked = vscale * d @ x @ np.linalg.inv(d)
    prob = np.diag(leaked.conj().T @ leaked).real
    reference = prob / sum(prob)
    gram = d @ d / (np.trace(d @ d) / 3)
    residual = [np.linalg.norm(gram @ gate - gate @ gram) for gate in [x, z]]
    assert np.allclose(single_loop.conj().T @ single_loop, vscale ** 2 * eye)
    def laplacian_spectrum(n):
        unit, shift, clock, _ = weyl(n)
        maps = [np.kron(unit, g) - np.kron(g.T, unit) for g in (shift, clock)]
        summed = sum(op.conj().T @ op for op in maps)
        values = np.linalg.eigvalsh(summed)
        return dict(d=n, kernel_dimension=int(np.sum(abs(values) < 1e-8)),
                    first_positive_eigenvalue=float(values[1]))
    return dict(edges=edge_data, first_edge_pulses=pulse,
                B_ring_success=[float(np.linalg.norm(k[:, 0])**2) for k in rings],
                controlled_two_order_success=float(success),
                conditional_control_XY=[float(relative.real), float(relative.imag)],
                raw_joint_success_times_Y=float(success*relative.imag),
                one_route_squared_singular_values=[float(vscale ** 2)] * 3,
                new_route_leaked_success_by_label=prob.tolist(),
                selected_partner_trace_distance=float(0.5 * sum(abs(reference - 1/3))),
                shape_commutator_residual_norms=list(map(float, residual)),
                shape_anisotropy=float(np.linalg.norm(gram-eye)),
                commutator_spectra=[laplacian_spectrum(n) for n in cfg["dimension_checks"]])


def matches(actual, expected):
    if isinstance(actual, dict):
        return actual.keys() == expected.keys() and all(matches(v, expected[k]) for k,v in actual.items())
    if isinstance(actual, list):
        return len(actual) == len(expected) and all(matches(a,b) for a,b in zip(actual,expected))
    return bool(np.isclose(actual, expected, atol=2e-9, rtol=2e-9))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = run()
    output = HERE / "results.json"
    if args.check:
        assert matches(result, json.loads(output.read_text(encoding="utf-8")))
        print("3079 two switched paths, order readout, Gram gap and reducible counterexample checked")
    elif args.write:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    else:
        print(json.dumps(result, indent=2))
