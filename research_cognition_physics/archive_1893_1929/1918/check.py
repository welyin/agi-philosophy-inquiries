"""Check the birth, physical sorting and energy-compensated triangle step by step."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SEEDS = HERE.parents[2] / "猜想" / "知行闭环的分化与物质生成猜想" / "闭环分化验证"


def actual_sort(source):
    sys.path.insert(0, str(SEEDS))
    try:
        import importlib
        gate = importlib.import_module(Path(source).stem).ENCODE
    finally:
        sys.path.pop(0)
    y = np.array([[1, 1], [1j, -1j]]) / math.sqrt(2)
    pair = np.kron(y, y).conj().T @ gate @ y
    sort = np.zeros((8, 8))
    for a in range(2):
        for b in range(2):
            for m in range(2):
                tmp = m ^ a
                x, z = (b, a) if tmp else (a, b)
                # A possible occupied-fermion exchange sign cancels in the inverse.
                sort[4*x + 2*z + tmp, 4*a + 2*b + m] = (-1)**tmp
    assert np.array_equal(sort.T @ sort, np.eye(8))
    encode = np.kron(pair, np.array([[1], [0]]))
    fixed = sort @ encode
    expect = np.zeros_like(fixed)
    expect[2, 0], expect[3, 1] = 1, -1
    assert np.allclose(fixed, expect)
    assert np.allclose(encode.conj().T @ sort.T @ fixed, np.eye(2))
    return fixed


def loop(n, sign, reserve, quantum):
    # Link i points from vertex i+1 to vertex i; positive physical circulation increments it.
    flux = [n] * 3
    battery = [reserve-quantum*n*n] * 3
    current = 0
    for _ in range(3):
        next_site = (current + sign) % 3
        edge = current if sign == 1 else next_site
        old = flux[edge]
        flux[edge] += sign
        battery[edge] -= quantum*(flux[edge]**2-old**2)
        assert min(battery) >= 0
        charges = [int(i == next_site) - int(i == 0) for i in range(3)]
        assert [flux[(i-1) % 3]-flux[i] for i in range(3)] == charges
        assert all(b + quantum*f*f == reserve for f, b in zip(flux, battery))
        current = next_site
    assert current == 0 and flux == [n+sign]*3
    return n+sign


def calculate():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    fixed = actual_sort(cfg["seed"])
    occupied = cfg["initial_contiguous_circulations"]
    d = len(occupied)
    assert occupied == list(range(d))
    n_all = list(range(-1, d+1))
    embed = np.eye(len(n_all))[:, 1:d+1]
    routes = {}
    for sign in (-1, 1):
        out = np.zeros_like(embed)
        for j, n in enumerate(occupied):
            arrival = loop(n, sign, cfg["reserve_energy_per_link"], cfg["electric_energy_unit"])
            out[n_all.index(arrival), j] = 1
        routes[sign] = out
    k1 = embed.T @ routes[1]
    k2 = routes[-1].T @ routes[1]
    assert np.array_equal(k2, k1 @ k1)
    turn = math.pi/(d+1)
    eigs = np.linalg.eigvalsh((k1+k1.T)/2)
    sharp = eigs[-1]
    gap = eigs[-1] - eigs[-2]
    assert abs(sharp-math.cos(turn)) < 1e-13
    assert np.isclose(gap, math.cos(turn)-math.cos(2*turn))
    num = np.arange(d)
    envelope = np.sqrt(2/(d+1))*np.sin((num+1)*turn)
    rows = []
    for multiple in cfg["preparation_angles_over_pi"]:
        phi = math.pi*multiple
        state = envelope * np.exp(-1j*num*phi)
        moment = [np.vdot(state, k @ state) for k in (k1, k2)]
        expected_two = math.cos(2*turn) + 2*math.sin(turn)**2/(d+1)
        assert abs(moment[0] - np.exp(1j*phi)*sharp) < 1e-13
        assert abs(moment[1] - np.exp(2j*phi)*expected_two) < 1e-13
        # Every logical matrix element, including in a reference-entangled input, gets the same branch overlap.
        assert np.allclose(np.kron(fixed, embed).conj().T @ np.kron(fixed, routes[1]), np.kron(np.eye(2), k1))
        quant = lambda x: round(float(x), 10) + 0.0
        rows.append({"phi_over_pi": multiple, "one_turn_Re_Im": [quant(moment[0].real), quant(moment[0].imag)],
                     "two_turn_Re_Im": [quant(moment[1].real), quant(moment[1].imag)],
                     "one_turn_real_and_imaginary_bright_probabilities":
                         [quant((1+moment[0].real)/2), quant((1+moment[0].imag)/2)],
                     "two_turn_real_bright": quant((1+moment[1].real)/2)})
    return {"contiguous_flux_states":d, "one_extra_flux_level_on_both_sides":True,
            "local_Gauss_and_energy_steps_checked":2*d*3,
            "optimal_single_protocol_visibility":round(float(sharp), 10),
            "least_disturbance_of_any_purification_in_one_winding_trace_distance":round(math.sin(turn), 10),
            "single_moment_certification_gap":round(float(gap),10),
            "second_read_probability_error_for_first_visibility_shortfall_0_00125":
                round(math.sqrt(.00125 / gap),10),
            "example_preparations":rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    wire = json.dumps(result, indent=2) + "\n"
    path = HERE/"results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf8")) == result
    else:
        path.write_text(wire, encoding="utf8")
    print("1918 main", hashlib.sha256(wire.encode()).hexdigest()[:12])
