"""Read a signed four-setting exchange loop from independently measured differential forces."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]], complex)
Z = np.diag([1, -1])
EYE = np.eye(2)


def plus_projector(matrix):
    _, vecs = np.linalg.eigh(matrix)
    return np.outer(vecs[:, -1], vecs[:, -1].conj())


def cycle_permutation():
    # The signed convention is fixed physically by advancing the slot labels.
    gate = np.zeros((16, 16))
    for index in np.ndindex(2, 2, 2, 2):
        before = np.ravel_multi_index(index, (2,)*4)
        after = np.ravel_multi_index(index[-1:]+index[:-1], (2,)*4)
        gate[after, before] = 1
    return gate


def compact(obj):
    if isinstance(obj, dict):
        return {k: compact(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [compact(x) for x in obj]
    if isinstance(obj, (float, np.floating)):
        return 0.0 if abs(obj) < 1e-10 else float(f"{obj:.10g}")
    return obj


def calculate():
    old = json.loads((HERE.parent/"../archive_1855_1892/1865/results.json").read_bytes())["static"]
    lapse, exchange = old["K"], old["one_grid_energy_KG"]/20
    detuned = exchange/np.sqrt(3)
    heights = lambda s: 1+(lapse-1)*s
    steps, quadrature = np.polynomial.legendre.leggauss(40)
    cycle = cycle_permutation()
    rows = []
    for sign in (-1, 0, 1):
        def phase(s):
            return sign*np.pi/2*(s+0.12*np.sin(2*np.pi*s))

        def material(s, detuning):
            return heights(s)*(exchange*(np.cos(phase(s))*X+np.sin(phase(s))*Y)+detuning*Z)

        measured = np.zeros(2)
        for s, weight in zip((1+steps)/2, quadrature/2):
            ue = np.exp(1j*phase(s))
            angular_slope = sign*np.pi/2*(1+0.24*np.pi*np.cos(2*np.pi*s))
            dxy = exchange*ue*(lapse-1 + 1j*heights(s)*angular_slope)
            derivative = dxy.real*X+dxy.imag*Y
            for j, axis in enumerate((X, Y)):
                # Two transported and separately prepared force samples; the scalar load cancels.
                measured[j] += weight*np.trace(derivative@axis).real/2
        w = (1+measured[0]/exchange+1j*measured[1]/exchange)/lapse
        assert abs(w-np.exp(1j*phase(1))) < 1e-12
        projectors = [plus_projector(material(s, u)) for s,u in
                      [(0, 0), (1, 0), (1, detuned), (0, detuned)]]
        p0, p1, p2, p3 = projectors
        b = np.trace(p0@p3@p2@p1)
        factor = np.cos(np.pi/12)**2
        prediction = factor*(0.5+0.5*w.conjugate())*(0.75+0.25*w)
        assert abs(b-prediction) < 1e-12
        product_state = np.kron(np.kron(p0, p1), np.kron(p2, p3))
        assert abs(b-np.trace(cycle@product_state)) < 1e-12
        conditioned = p0@p3@p2@p1@p0
        pass_rate = np.trace(conditioned@conditioned.conj().T).real
        assert abs(pass_rate-abs(b)**2) < 1e-12
        quasistatic = [np.linalg.eigvalsh(material(s,u))[-1] for s,u in
                      [(0, 0), (1, 0), (1, detuned), (0, detuned)]]
        work = np.roll(quasistatic, -1) - quasistatic
        assert abs(work.sum()) < 1e-13
        assert np.allclose(quasistatic, [exchange,lapse*exchange,lapse*np.hypot(exchange,detuned),
                                         np.hypot(exchange,detuned)])
        rows.append({"winding_sign": sign, "integrated_differential_work_over_2J": list(measured/exchange),
                     "four_quasistatic_plus_branch_work_increments": list(work),
                     "cyclic_trace_real_imag": [b.real,b.imag],
                     "sequential_all_plus_from_initial_plus": pass_rate,
                     "calibrated_cycle_Y_plus": (1+b.imag)/2})
    assert abs(rows[0]["sequential_all_plus_from_initial_plus"]-
               rows[2]["sequential_all_plus_from_initial_plus"]) < 1e-12
    return compact({"same_material_clock_ratio": lapse, "exchange_in_energy_units": exchange,
                    "histories": rows, "postselection_note": "sequential rate conditional on a prepared first plus state"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = calculate()
    payload = json.dumps(result, indent=2)+"\n"
    path = HERE/"independent_results.json"
    if parser.parse_args().check:
        assert result == json.loads(path.read_bytes())
    else:
        path.write_text(payload, encoding="utf-8")
    print("1894 independent", hashlib.sha256(payload.encode()).hexdigest()[:12])
