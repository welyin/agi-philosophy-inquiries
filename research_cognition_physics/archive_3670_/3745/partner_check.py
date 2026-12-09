"""Propagate an inaccessible partner and the finite work record through actual rail-loss scales."""
import argparse
import json
from math import comb, cos, exp, pi, sqrt
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def calculate():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    src = json.loads((HERE/cfg["experiment"]).read_text(encoding="utf8"))
    t = src["dt_ns"]/1000
    probs = [d["pr"]*exp(-t/d["T1_us"]) for d in (src["rails"]["A"],src["rails"]["B"])]
    # Workspace axes: partner (A,B), receiver (vac,A,B), reference 1, reference 2,
    # orthogonal environments (success, A loss, B loss). A raises on write.
    def propagate(q, mode, support):
        weights = np.sqrt(2/(support+1))*np.sin(np.arange(1,support+1)*pi/(support+1))
        r = np.zeros(support+2)
        r[1:-1] = weights
        unshifted = np.outer(r,r)
        raised = np.roll(unshifted,1,axis=0)
        if mode == "middle":
            returned = raised
        elif mode == "same":
            returned = np.roll(raised,-1,axis=0)
        else:
            returned = np.roll(raised,-1,axis=1)
        psi = np.zeros((2,3,*unshifted.shape,3))
        for i, after, lost in [(0,returned,raised),(1,unshifted,unshifted)]:
            psi[i,i+1,:,:,0] = sqrt(q[i]/2)*after
            psi[i,0,:,:,i+1] = sqrt((1-q[i])/2)*lost
        m = psi.reshape(6,-1)
        rho = m@m.T
        assert abs(np.trace(rho)-1) < 1e-12
        transpose = rho.reshape(2,3,2,3).transpose(2,1,0,3).reshape(6,6)
        neg = -sum(min(0.,v) for v in np.linalg.eigvalsh(transpose))
        coherence = {"same":1., "middle":cos(pi/(support+1)),
                     "separate":cos(pi/(support+1))**2}[mode]
        assert abs(neg - sqrt(q[0]*q[1])*coherence/2)<1e-12
        return float(neg)
    pgood = sum(probs)/2
    results = {}
    for support in [1,cfg["battery_L"]]:
        results[str(support)] = {"middle_before_loss":propagate([1.,1.],"middle",support),
                                 "whole_same_reference":propagate(probs,"same",support),
                                 "whole_separate_references":propagate(probs,"separate",support)}
    debt = .5*(1-probs[0])
    trials = 100
    dist = [comb(trials,i)*debt**i*(1-debt)**(trials-i) for i in range(trials+1)]
    k = next(j for j in range(trials+1) if sum(dist[:j+1])>=.99)
    return {"ideal_retrieval_before_collection":probs, "average_Bell_source_output_probability":pgood,
            "negativities_with_vacuum_included":results,
            "common_bank_negativity_conditioned_on_a_photon":results["1"]["whole_same_reference"]/pgood,
            "ideal_equalized_erasure_probability_of_delivery":min(probs),
            "expected_unreturned_work_steps_per_initialized_trial":debt,
            "expected_unreturned_J_per_100_trials":trials*debt*src["planck"]*
                    ((src["rails"]["B"]["GHz"]-src["rails"]["A"]["GHz"])*1e9),
            "debt_99pct_quantile_100_independent_trials":k,
            "conservative_headroom_including_current_write":k+1,
            "probability_debt_at_or_below_quantile":sum(dist[:k+1])}


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    q=calculate()
    if ap.parse_args().check:
        saved=json.loads((HERE/"partner_results.json").read_text(encoding="utf8"))
        def verify(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for k in a: verify(a[k],b[k])
            else:
                assert np.allclose(a,b,rtol=1e-11,atol=1e-36)
        verify(q,saved)
        print("3745 explicit partner, loss and finite work store verified")
    else:
        print(json.dumps(q,indent=2))
