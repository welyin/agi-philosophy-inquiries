"""Two mobile quantum angular contacts. Exact outer charge, convergent inner ladder."""
import argparse
import itertools
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
IDENT = np.eye(4)
OMEGA = .7
ER = .3
TIMES = (.4, 1., 2., 4.)


def swap(a, b):
    p = IDENT.copy()
    p[[a, b]] = p[[b, a]]
    return p


K = 2 * (swap(0, 1) + swap(0, 3)) - 2 * IDENT
G = (IDENT - swap(1, 2)) / 2
F = (IDENT - swap(2, 3)) / 2
S = np.ones(4) / 2
EXC = (IDENT[:, 0] - S / 2) * 2 / math.sqrt(3)


def second_moments(outer, inner):
    fourier = {}
    for a, b, c, d in itertools.product((0, 1), repeat=4):
        ua = (IDENT - outer, outer)[a] @ (IDENT - inner, inner)[b]
        ub = (IDENT - outer, outer)[c] @ (IDENT - inner, inner)[d]
        key = (a - c, b - d)
        fourier[key] = fourier.get(key, 0.) + ua @ K @ ub.T
    return [sum(key[i] ** 2 * np.linalg.norm(v @ EXC) ** 2
                for key, v in fourier.items()) for i in (0, 1)]


def tail(x, first):
    # Exponential-series tail, bounded above by a geometric series.
    assert x < first + 1
    return x ** first / math.factorial(first) / (1 - x / (first + 1))


def simulate(outer, inner, depth):
    # Conjugate only by exp(-i theta G_outer). Conserved outer Fourier index = 0.
    low = IDENT - inner
    static = OMEGA * (low @ K @ low + inner @ K @ inner)
    down = OMEGA * inner @ K @ low
    hop_norm = np.linalg.norm(down, ord=2)
    m = np.arange(-depth, depth + 1)
    h = np.kron(np.diag(ER * m**2), IDENT) + np.kron(np.eye(len(m)), ER * outer + static)
    h += np.kron(np.diag(np.ones(len(m)-1), 1), down)
    h += np.kron(np.diag(np.ones(len(m)-1), -1), down.T)
    eig, vec = np.linalg.eigh(h)
    initial = np.zeros((len(m), 4))
    initial[depth] = EXC
    coefficients = vec.T @ initial.ravel()
    energy = float(initial.ravel() @ h @ initial.ravel())
    rows = []
    for t in TIMES:
        st = (vec @ (np.exp(-1j*t*eig)*coefficients)).reshape(-1, 4)
        probabilities = np.sum(abs(st)**2, axis=1)
        second = float(m**2 @ probabilities)
        outer_p = float(np.vdot(st, st @ outer).real)
        returned = (IDENT - outer) @ st[depth]
        overlap = np.vdot(EXC, returned)*np.exp(2j*OMEGA*t)
        p_return = float(np.vdot(returned, returned).real)
        p_bell = (1+p_return)/2
        # Dark partner S has exact energy 2 Omega, and both laboratory momenta zero.
        fixed_phase_f = abs(1+overlap)**2/(4*p_bell)
        phase_f = (1+abs(overlap))**2/(4*p_bell)
        kin = ER * (outer_p + second)
        interaction = (float(np.vdot(st, st@static.T).real)
                       + 2*float(np.vdot(st[:-1], st[1:]@down.T).real))
        assert abs(interaction + kin - energy) < 2e-12
        x = hop_norm*t
        norm_error = 2*tail(x, depth+1)
        kinetic_error = 4*ER*x*x*tail(x, depth)
        rows.append(dict(t=t, outer_mean_m=-outer_p, outer_p_nonzero=outer_p,
                         inner_mean_m=float(m @ probabilities), inner_m2=second,
                         inner_p_abs_ge_2=float(np.sum(probabilities[abs(m)>=2])),
                         outer_kinetic=ER*outer_p, inner_kinetic=ER*second,
                         energy_imbalance=ER*(outer_p-second),
                         interaction_energy=interaction, selected_spin_return=p_return,
                         Bell_return=p_bell, fixed_phase_Bell_fidelity=float(fixed_phase_f),
                         phase_corrected_Bell_fidelity=float(phase_f),
                         infinite_ladder_state_error_bound=norm_error,
                         inner_kinetic_error_bound=kinetic_error))
    return dict(energy0=energy, offdiagonal_norm=hop_norm, rows=rows)


def calculate():
    assert np.linalg.norm(G @ EXC) + np.linalg.norm(F @ EXC) < 2e-14
    assert abs(S @ EXC) < 2e-14
    nominal = simulate(G, F, 34)
    mirror = simulate(F, G, 34)
    smaller = simulate(G, F, 24)
    fields = ("outer_kinetic", "inner_kinetic", "inner_p_abs_ge_2", "fixed_phase_Bell_fidelity")
    diff = max(abs(x[f] - y[f]) for x,y in zip(nominal["rows"],smaller["rows"]) for f in fields)
    mirror_diff = max(abs(x[f] - y[f]) for x,y in zip(nominal["rows"], mirror["rows"]) for f in fields)
    assert max(diff, mirror_diff) < 1e-11
    c = second_moments(G,F)
    assert np.allclose(c,[4/3,8/3])
    assert nominal["rows"][-1]["inner_p_abs_ge_2"] > 1e-9
    return dict(omega=OMEGA, rotor_energy=ER, cutoff=34, short_time_m2_per_omega2=c,
                mirror_error=mirror_diff, smaller_cutoff_difference=diff, forward=nominal)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=2e-8,abs_tol=4e-12),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    path=HERE/"independent_results.json"
    result=calculate()
    if parser.parse_args().check:
        compare(result,json.loads(path.read_text(encoding="utf8")))
        print("3544 two ordered quantum rotors, angular recoil, energy and partner checks passed")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
