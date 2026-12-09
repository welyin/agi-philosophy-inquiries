"""Two aggregate raw readings bound a fixed-excitation GHZ overlap. Omran et al., Table S1."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SAMPLES = [(4,.893,.006,.710,.012,.852), (8,.797,.008,.516,.011,.745),
           (12,.695,.009,.371,.010,.643), (16,.629,.012,.282,.011,.582),
           (20,.585,.014,.211,.011,.542)]


def robust(n, pop, amp, p_width, a_width, calibration_box, loss=0):
    m = n//2
    a, b = .0063, .0227  # false one, false zero
    ae, be = (.0001, .0042) if calibration_box else (0,0)
    # Upper bound each positive factor separately, valid everywhere in the box.
    fp, fn, ok0, ok1 = a+ae, b+be, 1-a+ae, 1-b+be
    def score(i, j):
        return (fp**i * ok1**(m-i) * fn**j * ok0**(m-j) +
                ok0**i * fn**(m-i) * ok1**j * fp**(m-j))
    target = score(0,0)
    other = max(score(i,j) for i in range(m+1) for j in range(m+1)
                if (i,j) not in [(0,0),(m,m)])
    # The largest and smallest eigenvalues of the effective recorded parity.
    r0, r1 = 1-2*(a-ae), 1-2*(b-be)
    assert r0 >= r1 > 0
    diameter_half = (r0**n + r0**(n-1)*r1)/2
    true_pop = max(0, (pop-p_width-loss-other)/(target-other))
    true_double_coherence = max(0, (amp-a_width-2*loss)/diameter_half)
    return dict(target_trigger_ceiling=target, other_trigger_ceiling=other,
                matrix_element_ceiling=diameter_half, population_floor=true_pop,
                twice_coherence_floor=true_double_coherence,
                fidelity_floor=(true_pop+true_double_coherence)/2)


def calculate():
    out = {}
    for n, p, dp, a, da, fit in SAMPLES:
        central = robust(n,p,a,0,0,False)
        box = robust(n,p,a,dp,da,True)
        slope = .5/(central["target_trigger_ceiling"]-central["other_trigger_ceiling"]) + 1/central["matrix_element_ceiling"]
        out[str(n)] = dict(raw_population=p, raw_parity_amplitude=a, paper_inferred_fidelity=fit,
                          central_inputs=central, simultaneous_one_width_box=box,
                          sufficient_extra_flagless_loss_ceiling_central=max(0, (central["fidelity_floor"]-.5)/slope))
    # Endpoint pinching gate: maximal frequency 20 is unique for arbitrary two-level states.
    sign = np.array([1,-1]*10)
    assert sum(sign[::2]) == 10 and sum(sign[1::2]) == -10
    for grid, expected in [(39, .5), (41, 0)]:
        theta = 2*np.pi*np.arange(grid)/grid
        coefficient = np.mean(np.cos(19*theta)*np.exp(-20j*theta))
        assert abs(coefficient-expected)<1e-12
    return out


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    return round(float(x),10)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--check",action="store_true")
    options = p.parse_args()
    out = HERE/"independent_results.json"
    data = clean(calculate())
    if options.check:
        assert json.loads(out.read_text(encoding="utf-8")) == data
        print("3241 independent: OK")
    else:
        out.write_text(json.dumps(data, indent=2)+"\n",encoding="utf-8")
