"""Compose the physical collision amplitudes and old finite calorimeter."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())


def close(x,y):
    np.testing.assert_allclose(x,y,atol=2e-12,rtol=0)


def load_data_gate():
    old = runpy.run_path(str(HERE / CFG["gate_files"][1]))
    basis = list(combinations(range(4),2))
    I = np.eye(6)
    W = I[:, [basis.index((i,2+j)) for i,j in product(range(2),repeat=2)]]
    def exchange(pair):
        return I[:,[basis.index(old["permute_word"](z,pair)) for z in basis]]
    S = exchange(old["CFG"]["contact"])
    Xb = exchange(old["CFG"]["interchange_B"])
    G = (1+1j)/2*I+(1-1j)/2*S
    P = W@W.T
    m1 = G@W
    m2 = G.conj().T@Xb@P@m1
    success = W.T@Xb@P@m2
    # Direction d=1 if A has zero marks, d=0 if both are at A.
    phase = np.diag([1 if min(z)<2 else -1 for z in basis])
    fails = []
    for return_op, data in ((W.T@S,m1), (W.T@Xb@S,m2)):
        raw = (I-P)@data
        pair = [return_op@raw, return_op@phase@raw]
        close(pair[1], np.diag([1,1,-1,-1])@pair[0])
        fails.append(pair)
    expected = old["calculate"]()
    close(np.trace(success.conj().T@success).real/4,expected["two_ready_inputs_probability"])
    return success,fails


def as_fraction(x):
    f = F(float(x)).limit_denominator(65536)
    close(float(f),x)
    return f


def statistics(flip, success, fails, calorimeter, h):
    scale = CFG["weight_start"]
    N = CFG["weight_levels"]
    weights = [F(n,16) for n in CFG["bath_probabilities_over_16"]]
    signed = {q:F(0) for q in range(-2,3)}
    amounts = signed.copy()
    fail_mass = signed.copy()
    fail_signed = signed.copy()
    xxx = np.eye(16)[::-1]
    states_by_heat = {q:np.zeros((16,16),complex) for q in signed}
    # Initial thermal energy is read without resolving the retired ticket.
    for row in range(3):
        for e in (0,3):
            if row == 0:
                if e != 0:
                    continue
                K = success
            else:
                index = int(e==3)^int(flip)
                K = fails[row-1][index]/np.sqrt(2)
            col = K.reshape(-1)/2
            choi = np.outer(col,col.conj())
            prob = as_fraction(np.trace(choi).real)
            corr = as_fraction(np.trace(xxx@choi).real)
            for r,weight in enumerate(weights):
                initial = np.ravel_multi_index((e,r,scale),(4,4,N))
                meter,final,level = np.unravel_index(np.argmax(calorimeter[:,initial]),(4,4,N))
                assert meter==r and final==e
                q = int(h[final]-h[r])
                assert q==scale-level
                amounts[q] += prob*weight
                signed[q] += corr*weight
                states_by_heat[q] += float(weight)*choi
                if row:
                    fail_mass[q] += prob*weight
                    fail_signed[q] += corr*weight
    assert sum(amounts.values())==1 and sum(signed.values())==F(1,2)
    assert sum(fail_mass.values())==F(1,2)
    mean = sum(q*mass for q,mass in amounts.items())
    product_mean = sum(q*mass for q,mass in signed.items())
    correct = sum((fail_mass[q]+abs(fail_signed[q]))/2 for q in fail_mass)
    error = 1-2*correct
    return {
        "heat_order": list(amounts),
        "all_heat": list(map(str,amounts.values())),
        "all_signed_XXXX_by_heat": list(map(str,signed.values())),
        "conditional_failure_heat": [str(2*x) for x in fail_mass.values()],
        "conditional_failure_signed_XXXX_by_heat": [str(2*x) for x in fail_signed.values()],
        "mean_heat": str(mean), "mean_XXXX": str(sum(signed.values())),
        "mean_heat_times_XXXX": str(product_mean),
        "conditional_failure_optimal_Q_correction_error": str(error)
    }, sum(states_by_heat.values()), amounts


def run():
    source = runpy.run_path(str(HERE/CFG["gate_files"][0]))
    thermal = json.loads((HERE/CFG["bath_preparation"]).read_bytes())
    p = thermal["thermal_test"]["old_excitation"]
    close(np.kron([1-p,p],[1-p,p]),np.array(CFG["bath_probabilities_over_16"])/16)
    U = source["energy_gate"](CFG["weight_levels"])
    ok,fails = load_data_gate()
    direct,J,hot = statistics(False,ok,fails,U,source["H"])
    reverse,J2,hot2 = statistics(True,ok,fails,U,source["H"])
    close(J,J2)
    assert hot==hot2
    assert direct["mean_heat_times_XXXX"]=="-3/4"
    assert reverse["mean_heat_times_XXXX"]=="1/4"
    no_page = F(1,2)
    net_page = F(direct["conditional_failure_optimal_Q_correction_error"])
    def all_returns(error):
        ideal = F(1,2)+(1-error)/4
        return [str(ideal),str(1-ideal)]
    positive = sum(mass for bin_value,mass in hot.items() if bin_value>0)
    source_rate = F(1,4)
    return {"normal": direct, "pointer_inverted_on_fail": reverse,
            "all_return_optimal_choi_and_half_diamond":{
                "elapsed_failure_only":all_returns(no_page),
                "elapsed_failure_and_net_heat":all_returns(net_page),
                "elapsed_failure_and_final_bath_bin":all_returns(F(0))},
            "positive_heat_per_two_ready_codes_and_per_root":
                [str(positive), str(source_rate*positive)],
            "per_ready_root_joint_moment_when_failed_prepare_skips_meter":
                [str(source_rate*F(model["mean_heat_times_XXXX"])) for model in (direct,reverse)]}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    payload=(json.dumps(run(),indent=2)+"\n").encode()
    dest=HERE/"results.json"
    if args.check:
        if dest.read_bytes()!=payload:
            raise SystemExit("Joint heat and partner receipt changed")
    else:
        dest.write_bytes(payload)
    print("2038 main",sha256(payload).hexdigest()[:12])
