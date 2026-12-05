"""Independent retained-control measurement on the actual thermal route (round 1960)."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
IDENTITY = np.eye(2)
Y = np.array([[0, -1j], [1j, 0]])


def read(path):
    return json.loads((HERE/path).read_bytes())


def same(first, second):
    np.testing.assert_allclose(first, second, rtol=0, atol=2e-12)


def yield_from_effects(effects):
    eig = [np.linalg.eigvalsh(effect) for effect in effects]
    assert all(min(row) >= -1e-13 for row in eig)
    same(np.sum(effects, axis=0), IDENTITY)
    return float(sum(row[0] for row in eig))


def calculate():
    setup = read("inputs.json")
    h = [float(Fraction(v)) for v in setup["screen_click_if_heat_low_high"]]
    args = read("../../archive_1930_1965/1960/inputs.json")
    gate = runpy.run_path(str(HERE/"../../archive_1930_1965/1960/check.py"))["compose"](args)
    thermal = read("../../archive_1930_1965/1935/inputs.json")
    pa, pb = [thermal["probability_excited_"+i] for i in ("A","B")]
    subspace = [np.diag([int(i%2 == f) for i in range(8)]) for f in (0,1)]
    initial = ([0, 1], [-0.5j, math.sqrt(3)/2])
    gram = np.zeros((2,2,2), complex)
    for a,i in np.ndindex(2,2):
        weight = (pa if a else 1-pa)*(pb if i else 1-pb)
        columns = np.column_stack([gate @ np.kron(v, np.eye(4)[:, 2*a+i]) for v in initial])
        pieces = [columns.conj().T @ projector @ columns for projector in subspace]
        for part in pieces:
            same(part.imag, np.zeros((2,2)))
        gram += weight*np.array(pieces)
    same(gram.sum(axis=0), [[1,math.sqrt(3)/2],[math.sqrt(3)/2,1]])
    results = {}
    effects = {}
    for name, strength in [("only_heat",0),("retained_control",0.25)]:
        rows = []
        for f, joint in enumerate(gram):
            click = h[f]*IDENTITY + strength*Y
            # The native controlled on-branch carries the known physical pulse phase.
            # Rotate a separately calibrated reader axis, not the archived heat populations.
            native = np.diag([1, np.exp(1j*math.pi/6)])
            physical_joint = native.conj().T@joint@native
            oriented_reader = native@click@native.conj().T
            same(physical_joint*oriented_reader, joint*click)
            rows.extend([joint*click, joint*(IDENTITY-click)])
        click = rows[0]+rows[2]
        effects[name] = rows
        for row in rows:
            assert min(np.linalg.eigvalsh(row)) >= -1e-12
        b0, b1 = click.diagonal().real
        same([b0,b1],[27/56,97/224])
        # Outcome labels below are the actual prepared local Y signs (remote transposition reverses them).
        signs = [np.array([1, sign*1j])/math.sqrt(2) for sign in (1,-1)]
        bright = [float(np.vdot(v,click@v).real) for v in signs]
        same((bright[0]+bright[1])/2, 205/448)
        fine = yield_from_effects(rows)
        coarse = yield_from_effects([click, IDENTITY-click])
        same(coarse, 1-math.hypot(b0-b1,bright[0]-bright[1]))
        # Explicitly realize a pure efficient instrument and the local success filter.
        for effect in [click, IDENTITY-click]:
            lam, u = np.linalg.eigh(effect)
            k = (u*np.sqrt(lam))@u.conj().T
            inverse = math.sqrt(lam[0])*np.linalg.inv(k)
            same(inverse@k, math.sqrt(lam[0])*IDENTITY)
            assert np.linalg.norm(inverse,2) < 1+1e-12
        results[name] = {"prepared_Y_plus_minus_click":bright,"unconditional_click":(b0+b1)/2,
            "click_effect_imaginary_01":click[0,1].imag,
            "coarse_flag_extra_exact_gate_upper":coarse,"heat_and_click_flags_extra_exact_gate_upper":fine}
    for plain,other in zip(effects["only_heat"],effects["retained_control"]):
        same(plain.real,other.real)
    deltay = math.sqrt(3)/4
    same(np.diff(results["retained_control"]["prepared_Y_plus_minus_click"]),[-deltay])
    precision = 0.005
    robust = 1-math.hypot(max(0.,11/224-2*precision),max(0.,deltay-2*precision))
    return {"low_high_branch_cross_grams":gram[:,0,1].real.tolist(),
        "phase_readout_and_resource":results,"conditional_rate_abs_error_example":precision,
        "retained_control_conservative_coarse_extra_gate_upper":robust,
        "signed_remote_Y_labels_reverse_prepared_sign":True}


def tidy(value):
    if isinstance(value, dict):
        return {k:tidy(v) for k,v in value.items()}
    if isinstance(value,list):
        return [tidy(v) for v in value]
    if isinstance(value,(float,np.floating)):
        return round(float(value),12) or 0.0
    return value


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    options=parser.parse_args()
    result=tidy(calculate())
    wire=(json.dumps(result,indent=2)+"\n").encode()
    if options.check:
        assert result==read("independent_results.json"),"Stored result differs"
    else:
        (HERE/"independent_results.json").write_bytes(wire)
    print("1995 independent",hashlib.sha256(wire).hexdigest()[:12])
