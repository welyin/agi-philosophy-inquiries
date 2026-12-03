"""Move the actual four-leaf neutral code between two groups of four heat modules."""

import argparse
import hashlib
import itertools
import json
import runpy
from fractions import Fraction
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())
MOVE = runpy.run_path(str(HERE / CFG["leaf_move"]))["next_state"]
LEDGER = runpy.run_path(str(HERE / CFG["charge_ledger"]))["charges_and_energy"]
PAIRS = list(itertools.combinations(range(4), 2))
WORDS = [tuple(1 if i in pair else -1 for i in range(4)) for pair in PAIRS]


def close(a, b):
    np.testing.assert_allclose(a, b, atol=4e-12, rtol=0)


def scan(word, receiver, field, level, bad_slots=()):
    low, high = list(word), list(receiver)
    initial = LEDGER((low, high, field, level))
    amplitude = 1.0 + 0j
    trace = []
    for i, ready in enumerate(receiver):
        assert high[i] == ready
        nxt = MOVE("C", (low[i], high[i], field, level), CFG["top"],
                   lambda block: abs(block) <= CFG["top"])
        new_field, new_level = nxt[2:]
        if new_field != field:
            direction = (new_field - field) // 2
            # One underlying reciprocal dimer phase may depend on both edge
            # and energy block. Sorting endpoints gives the very same dimer on return.
            e_lower = min(field, new_field)
            j_lower_end = level if field == e_lower else new_level
            a, b, c = CFG["phase_check_coefficients"]
            angle = a + b*e_lower + c*j_lower_end
            if i in bad_slots:
                angle += np.pi
            pulse_sign = -ready
            amplitude *= -1j*pulse_sign*np.exp(1j*direction*angle)
        low[i], high[i], field, level = nxt
        assert LEDGER((low, high, field, level)) == initial
        trace.append((field, level))
    return tuple(low), tuple(high), trace, amplitude


def admitted(receiver, field):
    good = []
    for level in range(CFG["top"]+1):
        okay = True
        for word in WORDS:
            low, high, path, amp = scan(word, receiver, field, level)
            if high != word:
                okay = False
                continue
            assert low == receiver and path[-1] == (field,level)
            close(amp, 1.)
            for k,(new_field,new_level) in enumerate(path,1):
                h = word[:k].count(1) - receiver[:k].count(1)
                assert new_field == field+2*h
                assert new_level == level-h*(field+1+h)
        if okay:
            good.append(level)
    return good


def effective_map(receiver, field, level, bad_slots=()):
    # L maps the zero-sum subspace of four positions to odd complementary
    # words. Its adjoint extracts those same columns on arrival.
    L = np.array([[int(k == i or k == j)/np.sqrt(2) for k in range(4)]
                  for i,j in PAIRS])
    P = np.eye(4)-np.ones((4,4))/4
    L = L@P
    close(L.T@L, P)
    amps = []
    for word in WORDS:
        low,high,path,amp = scan(word,receiver,field,level,bad_slots)
        assert low == receiver and high == word and path[-1] == (field,level)
        amps.append(amp)
    encoded = np.diag(amps)@L
    end = L.T@encoded
    close(L@end, encoded)
    close(end.conj().T@end,P)
    return end


def load_and_holdout():
    loader = runpy.run_path(str(HERE/CFG["module_loader"]))["load_test"]()
    assert loader["readback_five_fair_paths"] == "1/16"
    assert loader["five_fair_paths_load"] == "3/64"
    P = np.eye(4)-np.ones((4,4))/4
    x = np.array([1,-1,0,0])/np.sqrt(2)
    swap12 = np.eye(4)[[1,0,2,3]]
    fixture = CFG["fixtures"]["alternating"]
    outcomes = {}
    for name,bad in (("matched",()),("signed_slot_2_and_4",(1,3))):
        end = effective_map(tuple(fixture["receiver"]),fixture["field"],2,bad)
        if not bad:
            close(end,P)
        test = end@x
        p_negative = (1-np.vdot(test,swap12@test).real)/2
        fidelity = abs(np.trace(end))**2/9
        close([p_negative,fidelity],[1,1] if not bad else [0,1/9])
        outcomes[name] = {"high_swap12_negative":round(p_negative,12),
                          "maximally_entangled_partner_overlap":round(fidelity,12)}
    return outcomes


def calculate():
    fixtures = {}
    theta = json.loads((HERE/CFG["thermal_ladder"]).read_bytes())
    r = 3.0**(1.-theta["static_clock_ratio"])
    close(r,theta["new_thermal_ladder_ratio"])
    exact_r = Fraction(1,3)
    for name,fixture in CFG["fixtures"].items():
        receiver, field = tuple(fixture["receiver"]), fixture["field"]
        levels = admitted(receiver,field)
        assert levels == ([1,2,3,4] if name == "alternating" else [0,1,2,3])
        f = sum(r**j for j in levels)/sum(r**j for j in range(5))
        f_exact = sum(exact_r**j for j in levels)/sum(exact_r**j for j in range(5))
        hs = {word[:k].count(1)-receiver[:k].count(1)
              for word in WORDS for k in range(5)}
        fixtures[name] = {"prefix_extra_positive_at_high":sorted(hs),
                          "full_code_ladder_levels":levels,
                          "thermal_admission":round(f,12),
                          "given_ready_source_module_transfer":round(f*3/1024,12),
                          "admission_at_r_one_third":str(f_exact),
                          "paid_end_to_end_at_r_one_third":str(f_exact*3/1024)}
    for e,receiver in itertools.product(range(-5,6),WORDS):
        assert len(admitted(receiver,e)) <= 4
    f0 = fixtures["alternating"]["thermal_admission"]
    f1 = fixtures["grouped"]["thermal_admission"]
    close((1-f1)/(1-f0),r**4)
    modules = json.loads((HERE/CFG["module_results"]).read_bytes())
    cut = str(CFG["module_cycles_per_end"])
    distances = modules["shell_and_full_module_distance_upper"].values()
    return {"round":2050, "fixtures":fixtures, "maximum_fixed_scan_passing_levels":4,
            "rejected_ladder_ratio_grouped_over_alternating":round(r**4,12),
            "high_receiver_independent_tests":load_and_holdout(),
            "per_station_sealed_prefix":{q:max(item[cut][q] for item in distances)
                                         for q in ("shell","full_module")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(calculate(),indent=2)+"\n").encode()
    output = HERE/"results.json"
    if args.check:
        if output.read_bytes().replace(b"\r\n",b"\n") != payload:
            raise SystemExit("Stored results differ")
    else:
        output.write_bytes(payload)
    print("2050 verified",hashlib.sha256(payload).hexdigest()[:12])
