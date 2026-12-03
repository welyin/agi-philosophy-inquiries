"""Certify a finite sign-and-work instrument with two real inverse-birth readers."""

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())
EYE = np.eye(9, dtype=complex)
S = EYE.reshape(3,3,3,3).transpose(1,0,2,3).reshape(9,9)
P = {"plus":(EYE+S)/2, "minus":(EYE-S)/2}
OTHER = {"plus":"minus", "minus":"plus"}


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=5e-12)


def round_value(v):
    return round(float(np.real(v)),12)+0.


def sqrt0(v):
    return np.sqrt(max(0.,float(np.real(v))))


def meter(sign, correct):
    tag = CFG["correct_meter_level"][sign if correct else OTHER[sign]]
    return tag, 2-tag


def verify_cells():
    initial = tuple(CFG["work_cell_initial_levels"])
    cases = list(product(range(CFG["work_cell_top"]+1),repeat=2))
    for sign,correct in product(P,(False,True)):
        finish = meter(sign,correct)
        permutation = {k:finish if k==initial else initial if k==finish else k for k in cases}
        assert len(set(permutation.values())) == len(cases)
        assert all(sum(v)==sum(k) and permutation[v]==k for k,v in permutation.items())


def sources():
    old = runpy.run_path(str(HERE/CFG["physical_source"]))
    raw,_,_ = old["prepared_leaf_pairs"](1)
    part = old["block"](raw,CFG["source_weight"])
    full = np.kron(part,part)
    q = np.linalg.norm(part)**2
    close(q,3/8)
    close(full,full[0,0]*EYE)
    test = runpy.run_path(str(HERE/CFG["effect_calibration"]))
    return q,full,*test["probes"]()


def evaluate(rows, source_data):
    q,prepared,same,mixed = source_data
    close(sum(k.conj().T@k for _,_,k in rows),EYE)
    out = {}
    signed_return = {}
    total_f = plain = crossed = 0.
    by_work = {}
    sector_only = []
    for s,proj in P.items():
        p = np.trace(proj).real/9
        positive = [k for label,work,k in rows if label==s and work==meter(s,True)]
        all_signed = [k for label,work,k in rows if label==s]
        effect = sum((k.conj().T@k for k in positive),np.zeros((9,9),complex))
        cal_same = np.trace(effect@same).real
        cal_mix = np.trace(effect@mixed).real
        measured_leak = cal_mix-2*cal_same/3 if s=="plus" else 2*cal_same/3
        # Same population, evaluated as a sum of squares for the synthetic
        # instrument so a cancellation at zero does not mimic a measurable error.
        leak = sum(np.linalg.norm(k@P[OTHER[s]])**2 for k in positive)/9
        close(measured_leak,leak)
        raw = sum(abs(np.vdot(prepared,k@prepared))**2 for k in positive)
        alt_raw = sum(abs(np.vdot(prepared,k@prepared@S.T))**2 for k in positive)
        a = sum(abs(np.trace(k)/9)**2 for k in positive)
        alt = sum(abs(np.trace(k@S)/9)**2 for k in positive)
        close([raw/q**4,alt_raw/q**4],[a,alt])
        truth = sqrt0(sum(abs(np.trace(proj@k)/9)**2 for k in positive))
        one = max(0.,sqrt0(a)-sqrt0((1-p)*leak))
        two = sqrt0((a+alt)/2-(1-p)*max(0.,leak))
        assert max(one,two) <= truth+3e-8
        total_f += truth
        plain += one
        crossed += max(one,two)
        by_work[s] = round_value(cal_mix)
        signed_return[s] = round_value(sum(abs(np.vdot(prepared,k@prepared))**2 for k in all_signed))
        sector_only.append(round_value(truth/p))
        out[s] = {"a":round_value(a),"crossed_a":round_value(alt),
                  "per_two_ready_roots_correct_work_and_return":round_value(raw),
                  "product_same_negative_or_positive_tag_rate":round_value(cal_same),
                  "mixed_tag_rate":round_value(cal_mix),"wrong_input_sector_mass":round_value(leak),
                  "true_fidelity_contribution":round_value(truth)}
    exact_signal = all(np.allclose(sum((k.conj().T@k for label,w,k in rows if label==s),
                                  np.zeros((9,9))),proj,rtol=0,atol=1e-12) for s,proj in P.items())
    bound = lambda root: min(1.,9*sqrt0(1-min(1.,root)**2))
    return {"tags":out,"true_cq_root_fidelity":round_value(total_f),
            "basic_root_lower":round_value(plain),"with_crossed_pairing_root_lower":round_value(crossed),
            "basic_half_diamond_upper":round_value(bound(plain)),
            "with_crossed_pairing_half_diamond_upper":round_value(bound(crossed)),
            "correct_work_by_sign":by_work,"ignore_work_two_root_return_by_sign":signed_return,
            "exact_sign_effects":bool(exact_signal),
            "sector_root_fidelities_if_exact_sign":sector_only if exact_signal else None}


def calculate():
    source = sources()
    verify_cells()
    omega = np.exp(2j*np.pi/3)
    v = np.diag([1,omega,omega**2])
    twist = np.kron(v,v)
    models = {"ideal":[], "right_work_with_good_return":[],
              "right_work_with_bad_return":[], "coherent_wrong_sign":[],
              "small_classical_work_error":[]}
    prob = CFG["finite_wrong_sign_probability"]
    coin = CFG["coin_for_work_phase_models"]
    for s,proj in P.items():
        correct,wrong = meter(s,True),meter(s,False)
        models["ideal"].append((s,correct,proj))
        models["right_work_with_good_return"].extend(((s,correct,np.sqrt(coin)*proj),
                                        (s,wrong,np.sqrt(1-coin)*twist@proj)))
        models["right_work_with_bad_return"].extend(((s,correct,np.sqrt(coin)*twist@proj),
                                        (s,wrong,np.sqrt(1-coin)*proj)))
        models["coherent_wrong_sign"].append((s,correct,np.sqrt(1-prob)*proj-np.sqrt(prob)*P[OTHER[s]]))
        models["small_classical_work_error"].extend(((s,correct,np.sqrt(1-prob)*proj),
                                                    (s,wrong,np.sqrt(prob)*proj)))
    result = {name:evaluate(rows,source) for name,rows in models.items()}
    first,second = (result[k] for k in ("right_work_with_good_return","right_work_with_bad_return"))
    for key in ("correct_work_by_sign","ignore_work_two_root_return_by_sign"):
        assert first[key] == second[key]
    close(first["true_cq_root_fidelity"],np.sqrt(coin))
    close(second["true_cq_root_fidelity"],0.)
    close(result["coherent_wrong_sign"]["with_crossed_pairing_root_lower"],np.sqrt(1-prob))
    # Noncommuting, nonprojective and wrong-work branches. The bound refers to the
    # complete instrument even when correct-tag columns leak across input sectors.
    rng = np.random.default_rng(2017)
    for _ in range(10):
        tall = rng.normal(size=(36,9))+1j*rng.normal(size=(36,9))
        isometry,_ = np.linalg.qr(tall)
        branches = [(s,meter(s,c),k) for (s,c),k in zip(product(P,(True,False)),np.split(isometry,4))]
        evaluate(branches,source)
    return {"real_source_each_weight_one":round_value(source[0]),
            "conversion_raw_over_normalized":round_value(source[0]**4),
            "complete_instrument_random_checks":10,"models":result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(),indent=2)+"\n").encode("utf-8")
    path = HERE/"results.json"
    if args.check:
        if path.read_bytes() != data:
            raise SystemExit("2017 source-and-work results differ")
    else:
        path.write_bytes(data)
    print("2017 main",hashlib.sha256(data).hexdigest()[:12])
