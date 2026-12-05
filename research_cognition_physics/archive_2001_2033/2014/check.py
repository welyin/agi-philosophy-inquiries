"""Test one physical work debit against the two independently oriented colour sectors."""

import argparse
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def tidy(value):
    return round(float(value), 12) + 0.0


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=3e-11)


def work_change(flux, bare, colour_change):
    return bare + F((flux + 2)**2 - flux**2, 4) + colour_change


def ensemble(table, grades, initial_cell):
    totals = dict.fromkeys(("arrival", "wrong", "error_low", "error_high", "low_plus",
                            "high_plus", "meter_one"), F(0))
    for i in range(2):
        for j in range(2):
            x = grades[i][j]
            first = work_change(-2, 1, 1)
            second = work_change(0, 1, x)
            assert (first, second) == (1, 2 + x)
            final = initial_cell - first - second
            if final < 0:
                continue
            weight = table[i][j]
            low, high = 1-i, 1-j
            # Full two-path Ramsey with actual ladder input and output parities.
            # -swap has eigenphase (-1)^sector_bit at each local material reader.
            fixed_phase = (-1)**(int(initial_cell+final)+3)
            for name, bit in (("error_low", low), ("error_high", high)):
                sign = fixed_phase * (-1)**bit
                probability = F((1-sign)**2, 4)
                assert probability == int(x != bit)
                totals[name] += weight * probability
            totals["arrival"] += weight
            totals["wrong"] += weight * (i != j)
            totals["low_plus"] += weight * low
            totals["high_plus"] += weight * high
            totals["meter_one"] += weight * x
    return totals


def conditioned(row):
    return {k: str(v/row["arrival"]) for k,v in row.items() if k!="arrival"}


def noncommuting_test():
    # Unit gain, real energy gap 1. A common energy operator can fail to commute
    # with either endpoint projector. Check both state-weighted norm theorems.
    lo = np.diag([1.,1.,0.,0.])
    hi = np.diag([1.,0.,1.,0.])
    common = (lo+hi)/2
    common[0,1] = common[1,0] = .06
    seed = np.array([[1,0,1j,0],[.3,1,0,0],[0,.1,1,0],[0,0,.2,1]], complex)
    rho = seed @ seed.conj().T
    rho /= np.trace(rho)
    def rms(op):
        return float(np.sqrt(np.trace(rho@op.conj().T@op).real))
    def pulse(h):
        eigen, basis = np.linalg.eigh(h)
        return (basis*np.exp(-1j*eigen*np.pi))@basis.conj().T
    p = rms(lo-hi)**2
    energy_bound = (rms(lo-common)+rms(hi-common))**2
    v = pulse(common)
    phase_bound = ((rms(v-pulse(lo))+rms(v-pulse(hi)))/2)**2
    for h in (lo,hi):
        z = np.trace(rho@v.conj().T@pulse(h))
        close(rms(v-pulse(h))**2,2-2*z.real)
    assert p <= min(energy_bound,phase_bound) + 1e-12
    return {"wrong":tidy(p), "energy_upper":tidy(energy_bound), "echo_upper":tidy(phase_bound)}


def calculate():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    source = runpy.run_path(str(HERE/cfg["source"]))
    transport = runpy.run_path(str(HERE/cfg["colour_channel"]))
    pair = source["block"](source["prepared_leaf_pairs"](1)[0],1)
    born = np.linalg.norm(pair)**2
    close(born,float(F(cfg["old_born_pair_acceptance"])))
    bell = np.kron(pair,pair)/born
    close(bell,bell[0,0]*np.eye(9))
    low_prior = [F(2,3),F(1,3)]
    close([np.linalg.norm(bell@p.T)**2 for p in transport["PROJ"]],list(map(float,low_prior)))
    assert list(map(F,cfg["casimir_plus_minus"]))==[F(10,3),F(4,3)]
    assert cfg["initial_electric_flux"]==-2 and cfg["bare_cost_per_packet"]==cfg["first_colour_cost"]==1
    r = json.loads((HERE/cfg["work_ladder"]).read_bytes())["new_thermal_ladder_ratio"]
    thermal = np.array([r**j for j in range(5)])
    thermal /= sum(thermal)
    out = {}
    for name, model in cfg["models"].items():
        probs = list(map(F,model["p_high_plus_given_low"]))
        table = [[a*b,a*(1-b)] for a,b in zip(low_prior,probs)]
        routing = transport["verify_route"](np.array([[float(p),float(1-p)] for p in probs]),bell)
        close(np.array(table,dtype=float),routing["full_chosen_source_joint"])
        rows = [ensemble(table,model["x_by_low_high"],cell) for cell in range(5)]
        full = rows[cfg["physical_initial_work_cell_for_blind_test"]]
        assert full["arrival"] == 1
        el,eh,pm = [full[k] for k in ("error_low","error_high","wrong")]
        assert abs(el-eh)<=pm<=min(el+eh,2-el-eh)
        accepted = sum(thermal[j]*float(t["arrival"]) for j,t in enumerate(rows))
        wrong = sum(thermal[j]*float(t["wrong"]) for j,t in enumerate(rows))
        out[name] = {"raw_joint":[[str(v) for v in row] for row in table],
                     "active_dimension":routing["minimum_final_pure_environment_dim"],
                     "sharp_j4":conditioned(full), "j3_accepted":str(rows[3]["arrival"]),
                     "j3_conditional":conditioned(rows[3]) if rows[3]["arrival"] else None,
                     "thermal_double_arrival_per_original_two_tree_attempt":tidy(born**2*accepted),
                     "wrong_given_thermal_double_arrival":tidy(wrong/accepted)}
    pars = cfg["confidence_example"]
    one_limit = 1-(pars["combined_failure_budget"]/2)**(1/pars["independent_trials_per_setting"])
    return {"round":2014,"two_root_probability":tidy(born**2),"gibbs_input_probs":list(map(tidy,thermal)),
            "j4_and_two_roots_per_attempt":tidy(born**2*thermal[4]),
            "rows":out,"noncommuting":noncommuting_test(),
            "illustration_zero_errors_100_each_upper":tidy(2*one_limit)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    path=HERE/"results.json"
    data=json.dumps(result,ensure_ascii=False,indent=2)+"\n"
    if args.check:
        assert result==json.loads(path.read_bytes()),"stored numerical contract changed"
    else:
        path.write_bytes(data.encode())
    print(f"2014 OK {hashlib.sha256(data.encode()).hexdigest()[:12]}")
