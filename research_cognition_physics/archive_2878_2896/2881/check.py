"""Absolute replica work on the original box and a finite smeared-current coefficient."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text("utf-8"))


def replica(spacing, lengths, clock, old_budget):
    dims = [round(L/spacing) for L in lengths]
    axes = [np.cos(2*math.pi*np.fft.fftfreq(n)) for n in dims]
    cos_y, cos_z = axes[1][:,None], axes[2][None,:]
    scaled_variance_sum = np.zeros(3)
    for cos_x in axes[0]:
        inverse = 0.5/np.sqrt(spacing**2+2*(3-cos_x-cos_y-cos_z))
        scaled_variance_sum += [cos_x*inverse.sum(), (cos_y*inverse).sum(), (cos_z*inverse).sum()]
    count = math.prod(dims)
    h = scaled_variance_sum/count
    seam = 2*dims[0]*dims[1]*h[2]/spacing
    all_bonds = count*h.sum()/spacing
    return {"sites":count, "nearest_QQ_over_a":h.tolist(), "work_seam_over_m":seam,
            "work_all_over_m":all_bonds, "fixed_bank_fraction_seam":seam/old_budget,
            "fixed_bank_fraction_all":all_bonds/old_budget, "per_site_clock_bank_fraction_all":all_bonds/(clock*count)}


def summarize():
    cfg = read("inputs.json")
    base_a = read(cfg["original_grid"])["initial_spacing_times_mass"]
    normal = read(cfg["original_grid"])["normal_length_in_inverse_mass"]
    lengths = read(cfg["shape"])["rectangles_in_inverse_higgs_mass"]["narrow"]+[normal]
    clock = read(cfg["old_clock"])["initial_bank_per_site_over_m"]
    volume = math.prod(lengths)
    area = math.prod(lengths[:2])
    total = clock * round(volume/base_a**3)
    finite = {str(a):replica(a,lengths,clock,total) for a in cfg["mass_times_spacings"]}
    old = read(cfg["old_costs"])["histories"]["narrow"]
    assert math.isclose(finite[str(base_a)]["work_seam_over_m"],old["seam_two_copy_cost_over_m"],rel_tol=1e-11)
    assert math.isclose(finite[str(base_a)]["work_all_over_m"],old["all_bonds_cost_over_m"],rel_tol=1e-11)
    bounds={}
    for den in cfg["rigorous_lower_bound_denom"]:
        a=1/den
        c=6+a*a
        path_lower=1/(4*c**1.5)+75/(32*c**3.5)
        seam=2*area*path_lower/a**3
        all_bonds=3*volume*path_lower/a**4
        bounds[str(den)]={"seam_over_original_bank_lower":seam/total,
                         "all_over_original_bank_lower":all_bonds/total,
                         "all_over_refined_bank_lower":3*path_lower/(clock*a)}
    assert bounds["128"]["seam_over_original_bank_lower"]>1
    assert bounds["16"]["all_over_original_bank_lower"]>1
    assert bounds["2048"]["all_over_refined_bank_lower"]>1
    w=cfg["current_window_halfwidth_over_inverse_mass"]
    K=2*math.pi*cfg["current_wavenumber_index_in_z"]/normal
    omega_l=math.hypot(1,K)
    omega_sum=1+omega_l
    gain=math.sin(omega_sum*w/2)/(omega_sum*w/2)
    # Two distinct species; retain the k=0,l=+K ordered pair only.
    one_pair = omega_sum*(omega_l-1)**2/(16*omega_l)*gain**4
    spectral_sum_cap=math.prod(1+4*L/math.pi for L in lengths)
    all_pair_cap=4*K*K/2 * spectral_sum_cap/w**4
    assert 0<one_pair<all_pair_cap<total
    return {"initial_bank_over_m":total, "finite_boxes":finite, "universal_budget_tests":bounds,
            "triangular_current_per_epsilon_squared_m":{"one_pair_lower":one_pair,"all_pairs_upper":all_pair_cap}}


def same(left,right):
    if isinstance(left,dict): return left.keys()==right.keys() and all(same(left[k],right[k]) for k in left)
    if isinstance(left,list): return len(left)==len(right) and all(same(x,y) for x,y in zip(left,right))
    return math.isclose(left,right,rel_tol=1e-10,abs_tol=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    opts=parser.parse_args()
    output=summarize()
    if opts.check: assert same(output,read("results.json"))
    else: (HERE/"results.json").write_text(json.dumps(output,indent=2)+"\n",encoding="utf8")
    print("2881 finite-work refinements and smeared current PASS")
