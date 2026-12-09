"""Finite thermal-cell ledger and a two-port, two-tick event prediction."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def route_table(q, qc, theta):
    qh = 2*q-qc
    out = []
    for side, bank in itertools.product((-1, 1), repeat=2):
        prob = (1+theta*side*bank)/4
        u = qh if bank == 1 else qc
        for exc in (0, 1):
            out.append((side, exc, prob*(u if exc else 1-u)))
    return out


def calculate():
    c = read(HERE/"inputs.json")
    base = read(HERE/c["base"])
    m = read(HERE/c["mechanics"])
    f = read(HERE/c["source"])["marker_gap_Hz"]
    h, k = base["Planck_Js"], base["Boltzmann_J_per_K"]
    e = h*f
    logistic = lambda t: 1 / (1+math.exp(e/(k*t)))
    q = logistic(m["temperature_K"])
    qc = logistic(c["cold_preparation_K"])
    qh = 2*q-qc
    assert 0 < qc < q < qh < .5
    dt = c["slot_s"]
    a = -math.expm1(-m["recovery_rate_s"]*dt)
    # Bell partner for a process tomography check. Blocks carry the partner.
    bell = np.array([1,0,0,1],complex)/math.sqrt(2)
    rho = np.outer(bell,bell.conjugate())
    retained = np.eye(2)/2
    outputs = []
    cases = []
    for theta in c["route_correlations"]:
        src=route_table(q,qc,theta)
        total=sum(w*np.diag([1-x,x]) for _,x,w in src)
        outputs.append((1-a)*rho + a*np.kron(total,retained))
        qr = 2*sum(w*x for s,x,w in src if s==1)
        ql = 2*q-qr
        # Cold work bit, two successful swaps: outgoing cell in tick 2
        # carries the incoming excitation of tick 1. Zero final bit closes the cycle.
        counts=[0.,0.]
        for s,x,w in src:
            for other,y,v in src:
                if other == -s and x == 1 and y == 0:
                    counts[int(s==-1)] += a*a*w*v
        assert np.allclose(counts,[a*a*qr*(1-ql)/4,a*a*ql*(1-qr)/4])
        contrast = counts[0]-counts[1]
        dq=c["independent_incoming_occupation_halfwidth"]
        dp=c["common_occupation_halfwidth"]
        # A systematic bound on the TOTAL change of the signed probability,
        # in addition to occupation calibration uncertainties.
        eps=a*a*(dq+dp)/2+c["example_false_gate_records_total_prob"]
        current = (a/dt)*e*(qr-q)/2
        def entropy(p):
            return -sum(v*math.log(v) for v in (p,1-p) if v>0)
        # Mutual information of the ACTUAL incoming energy and its physical port.
        info = entropy(q) - (entropy(qr)+entropy(ql))/2
        info2 = 0.
        for side, bit, weight in src:
            p_side = qr if side == 1 else ql
            conditional = p_side if bit else 1 - p_side
            marginal = q if bit else 1 - q
            info2 += weight * math.log(conditional / marginal)
        assert abs(info-info2)<1e-14 and info+1e-14>=2*(qr-q)**2
        cases.append({"port_input_energy_information_bits":round(info/math.log(2),9),
                      "information_lower_bound_bits":round(2*(qr-q)**2/math.log(2),9),
                      "theta":theta,"q_right":round(qr,9),"q_left":round(ql,9),
                      "right_mean_power_to_work_bit_W":current,
                      "right_energy_50ns_over_h_MHz":round(current*c["number_slots"]*dt/h/1e6,6),
                      "two_order_probabilities":list(map(lambda v:round(v,10),counts)),
                      "order_ratio":round(counts[0]/counts[1],7),
                      "signed_contrast":round(contrast,10),
                      "predicted_contrast_band":[round(contrast-eps,10),round(contrast+eps,10)]})
    assert np.allclose(outputs[0],outputs[1],atol=1e-14)
    gap=cases[1]["predicted_contrast_band"][0]-cases[0]["predicted_contrast_band"][1]
    assert gap>0
    # Trial value in {-1,0,1}; state preparation, control, blank and readout costs per trial.
    count=math.ceil(8*math.log(2/.05)/gap**2)
    return {"gap_Hz":f,"equilibrium_occupation":round(q,9),
            "cold_and_hot_occupation":[round(qc,9),round(qh,9)],
            "specified_hot_temperature_K":round(e/(k*math.log((1-qh)/qh)),7),
            "per_slot_enable_probability":round(a,9),
            "steps_per_window":c["number_slots"], "cases":cases,
            "contrast_gap_including_readout_and_calibration":round(gap,10),
            "sufficient_prepared_trials_hoeffding_5pct":count,
            "conditional_status":"spectator ports are identical; local heat, physical sources and bath preparation remain to be measured"}

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=calculate()
    path=HERE/"results.json"
    if args.check:
        assert read(path)==result
    else:
        with path.open("x",encoding="utf8",newline="\n") as f:
            f.write(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(result,ensure_ascii=False))
