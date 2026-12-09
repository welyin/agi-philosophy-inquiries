"""Fixed two-disc calibration, momentum-resolved gap, and independent frequency transfer test."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def calculate(cfg, nodes):
    cal = cfg["dimer_fit"]
    reg = cfg["regular_DOS"]
    data = cfg["compressed_DOS"]
    transfer = cfg["transfer"]
    points, weights = np.polynomial.legendre.leggauss(nodes)
    t = 5 * (1 + points)
    weights = 5 * weights
    gamma = cal["gamma_per_mm"]

    def hopping(d):
        arg = gamma * d / 2
        kernel = np.exp(-arg * np.cosh(t))
        k0 = weights @ kernel
        k1 = weights @ (kernel * np.cosh(t))
        return cal["alpha_GHz"]*k0**2+cal["offset_GHz"], -cal["alpha_GHz"]*gamma*k0*k1

    def crossing(value):
        lo, hi = 11.,15.
        assert hopping(lo)[0] > value > hopping(hi)[0]
        for _ in range(60):
            mid=(lo+hi)/2
            if hopping(mid)[0] > value:
                lo=mid
            else:
                hi=mid
        return (hi+lo)/2

    original = hopping(reg["distance_mm"])[0]
    beta = 2-3*reg["third_over_first"]
    predictions = {}
    for key, scale in (("ratio_of_same_dimer",original),("absolute_regular_DOS",reg["first_GHz"])):
        critical = scale*beta
        rows = []
        for d in data["sampled_distance_mm"]:
            value, derivative = hopping(d)
            x = value-critical
            # At M the two eigenspaces have fixed opposite exchange parity.
            # Removing any common on-site frequency, their signed force difference has magnitude 2h|t'|.
            gap = 2*abs(x)
            prefac = cfg["planck_J_s"]*1e12
            upper_minus_lower = -2*np.sign(x)*derivative*prefac
            phase = np.exp(1j*np.pi)
            offdiag = -(value+2*scale*phase+reg["third_over_first"]*scale*(phase**2+2))
            eigen = np.linalg.eigvalsh([[0.,offdiag],[offdiag.conjugate(),0.]])
            assert abs(np.ptp(eigen)-gap)<1e-12
            rows.append(dict(d_mm=d, beta_from_dimer=value/scale,
                             M_pair_splitting_MHz=1000*gap, upper_minus_lower_force_N=upper_minus_lower,
                             bulk_nodes_merge_side="gapped" if x>0 else "two_nodes"))
        predictions[key]=dict(scale_GHz=scale, threshold_beta=beta, critical_d_mm=crossing(critical),
                              no_third_critical_d_mm=crossing(2*scale), samples=rows)
    d0, d1 = transfer["reference_d_mm"], transfer["holdout_d_mm"]
    gain=hopping(d1)[0]/hopping(d0)[0]
    f0=transfer["reference_GHz"]
    f1=transfer["holdout_GHz"]
    bare=transfer["isolated_GHz"]
    pred=bare+gain*(f0-bare)
    # One coordinate displaces all sites; the result is a generalized force conjugate to d.
    avg=-(f1-f0)/(d1-d0)*cfg["planck_J_s"]*1e12
    avg_pred=-(pred-f0)/(d1-d0)*cfg["planck_J_s"]*1e12
    return dict(dimer_at_regular_GHz=original, predictions=predictions,
                same_mode=dict(hopping_ratio=gain, prediction_GHz=pred, observed_GHz=f1,
                               predicted_shift_MHz=1000*(pred-f0), observed_shift_MHz=1000*(f1-f0),
                               residual_MHz=1000*(pred-f1), average_force_per_quantum_inferred_N=avg,
                               average_force_per_quantum_predicted_N=avg_pred))


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if isinstance(a,str):
        return a==b
    return abs(a-b) <= 1e-8*max(abs(a),abs(b),1e-28)+1e-35


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    rows=calculate(cfg,96)
    assert close(rows,calculate(cfg,64))
    target=HERE/"results.json"
    if args.check:
        assert close(rows,json.loads(target.read_bytes()))
    else:
        with target.open("x",encoding="utf8") as stream:
            stream.write(json.dumps(rows,indent=2)+"\n")
    print("threshold and independent-mode transfer checked")
