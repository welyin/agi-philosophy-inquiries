"""Reconstruct the one-pair witness and the two-copy, local-number-conserving readout."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def inferred(c, f, up, down):
    z = c / (4 * f)
    separable = math.sqrt(up * down)
    negative = (math.hypot(up - down, 2 * z) - (up + down)) / 2
    return {
        "raw_coherence_per_preparation": c / 4, "separated_coherence": z,
        "separable_coherence_limit": separable,
        "separated_concurrence_lower_bound": max(0., 2 * (z - separable)),
        "separated_negativity_lower_bound": max(0., negative),
        "conditional_phase_matched_bell_fidelity": (1-up-down)/2 + z,
        "unconditional_bell_overlap": f * ((1-up-down)/2 + z),
        "signed_two_copy_peak_raw": c**2/8,
        "two_copy_opposite_settings_difference_raw": c**2/4,
        "local_one_up_at_each_side_raw_probability_interval": [
            2 * f**2 * (up * down + z**2),
            2 * f**2 * (up * down + ((1-up-down)/2)**2)],
        "double_copy_PPT_excess_weight": 2 * f**2 * (z**2 - up*down)}


def sparse_operator(size, i, j):
    op = np.zeros((size,size), dtype=complex)
    op[i,j] = 1.
    return op


def independent_matrix_check(c, f, a, d):
    # Internal basis for one pair: up-up, up-down, down-up, down-down.
    # The imbalance is not fixed by the inputs. Choose two different realizations.
    z = c / (4*f) * np.exp(.713j)
    matrices = []
    to_cross = sparse_operator(16, 4*1+2, 4*2+1)
    probe = to_cross + to_cross.conj().T
    bits = np.array([[int(x) for x in f"{i:04b}"] for i in range(16)])
    # In (L1 R1 L2 R2) ordering, both transfer edges preserve each side's charge.
    for sites in ([0,2], [1,3]):
        local_number = np.diag(2 - bits[:, sites].sum(axis=1))
        assert np.max(np.abs(local_number @ probe-probe @ local_number)) == 0
    for frac in (.4, .62):
        rho = np.diag([a,frac*(1-a-d),(1-frac)*(1-a-d),d]).astype(complex)
        rho[1,2], rho[2,1] = z,z.conjugate()
        assert min(np.linalg.eigvalsh(rho)) >= 0
        joint = np.kron(rho, rho)
        peak = f**2 * np.trace(probe @ joint).real
        phase_flip = np.kron(np.diag([-1.,1.]),np.eye(2))
        shifted = np.kron(phase_flip @ rho @ phase_flip, rho)
        trough = f**2 * np.trace(probe @ shifted).real
        # Unregistered relative pi randomization of one preparation preserves each Z population.
        dephased = f**2*np.trace(probe @ ((joint+shifted)/2)).real
        assert np.isclose(peak,c**2/8) and np.isclose(trough,-peak)
        assert abs(dephased) < 1.e-12
        split = rho.reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4)
        negativity = -sum(min(v,0) for v in np.linalg.eigvalsh(split))
        accepted = (bits[:,[0,2]].sum(axis=1)==1) & (bits[:,[1,3]].sum(axis=1)==1)
        pn=f**2*np.trace(joint[np.ix_(accepted,accepted)]).real
        matrices.append({"fraction_of_antialigned_population":frac,"number_filter_success_raw":pn,
                         "signed_probe_raw":peak, "difference_with_phase_reversed":peak-trough,
                         "phase_randomized_readout":0., "negativity":negativity})
    return matrices


def compute():
    inp=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    m=inp["measurements"]
    c,dc=m["parity_peak_to_peak"]
    f,df=m["separation_success_fig3c"]
    a,da=m["same_spin_up_population"]
    d,dd=m["same_spin_down_population"]
    cb,dcb=m["reported_separable_contrast_limit"]
    vals=inferred(c,f,a,d)
    n=inp["sensitivity_widths"]
    lower_z=(c-n*dc)/(4*(f+n*df))
    larger_a,larger_d=a+n*da,d+n*dd
    return {"from_published_inputs":vals,"direct_comparison":{
        "separable_contrast_from_rounded_populations":4*math.sqrt(a*d),
        "reported_margin":c-cb,"margin_over_combined_independent_width":(c-cb)/math.hypot(dc,dcb)},
        "three_reported_widths_sensitivity_box_not_a_joint_confidence_level":{
         "coherence_at_least":lower_z,"separable_coherence_at_most":math.sqrt(larger_a*larger_d),
         "negativity_at_least":(math.hypot(larger_a-larger_d,2*lower_z)-larger_a-larger_d)/2,
         "two_copy_difference_raw_at_least":(c-n*dc)**2/4},
        "independent_16_state_contractions":independent_matrix_check(c,f,a,d)}


def clean(x):
    if isinstance(x, dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):
        return [clean(v) for v in x]
    if isinstance(x,float):
        return float(f"{x:.12g}")
    return x


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    mode=parser.parse_args()
    res=clean(compute())
    path=HERE/"results.json"
    if mode.check:
        assert res==json.loads(path.read_text(encoding="utf-8"))
        print("3241 verified")
    else:
        path.write_text(json.dumps(res,indent=2)+"\n",encoding="utf-8")
