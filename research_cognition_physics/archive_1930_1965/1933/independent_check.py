"""Narrow-pole identifiability and published, same-channel kaon comparisons."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def rnd(value):
    return round(float(value), 9)


def execute():
    # u is the unit continuum. Vectors represent accepted and unobserved modes.
    a, even = 0.4, 1.0
    spread = np.sqrt(1+even-a*a)
    ys = np.array([-1-spread,-1,0,-1+spread])
    xx = np.array([-3.,-1,0,1,4])
    scans, strengths, invisible = [], [], []
    for y in ys:
        norm2 = even-2*y
        leak = max(0., norm2-a*a-y*y)
        pole = np.array([a+1j*y, np.sqrt(leak)])
        reference = np.array([1,0])
        rate = np.array([np.linalg.norm(reference+pole/(x+1j))**2 for x in xx])
        np.testing.assert_allclose(rate,1+(2*a*xx+even)/(1+xx**2))
        strengths.append(norm2)
        invisible.append(leak)
        scans.append(rate)
    averaging = np.array([[.3,.2,.1,.2,.2],[.02,.05,.72,.05,.16]])
    np.testing.assert_allclose(averaging@scans[0], averaging@scans[-1])
    np.testing.assert_allclose(scans[0][1]+scans[0][3]-1,scans[0][2])
    # Exact rank at affine real numerator q=1+eps*x, before/after linear binning.
    eps = .03
    prop = (1+eps*xx)/(xx+1j)
    columns = np.stack([prop.real,-prop.imag,abs(prop)**2],axis=1)
    np.testing.assert_allclose(columns[:,2],eps*columns[:,0]+columns[:,1])
    assert np.linalg.matrix_rank(columns)==2
    # BESIII Table I in arXiv:2603.29854 PDF (printed cross sections,
    # measured at nine energies; no attempt to refit the experimental likelihood).
    vp = np.array([1.0355,1.0335,1.0333,1.0333,1.0333,1.0332,1.0332,1.0331,1.0326])
    sigma_vp = np.abs(1-np.sqrt(vp/1.0332))
    # BESIII fit parameters C and Phi, Table II, total (EM+strong) pole residue.
    phases = np.array([110.1,-106.8])
    residues = 1+np.array([3.18,3.77])*np.exp(1j*np.deg2rad(phases))
    bf_plus, bf_minus = 7.49,10.94  # 1e-5, published PRL abstract
    sigma_plus,sigma_minus = .41,.48
    gap = (bf_minus-2*sigma_minus)-(bf_plus+2*sigma_plus)
    # BABAR Table IV and BESIII independent dipion-tagged normalization, 1e-4.
    central_tag,sigma_tag = 3.072, math.hypot(.023,.050)
    sigma_direct = math.hypot(.20,.12)
    scale = math.hypot(sigma_tag,sigma_direct)
    delta = 3.36-central_tag
    return {
        "ideal_scan_x_minus1_0_plus1":[rnd(val) for val in scans[0][1:4]],
        "imaginary_overlap_family_demo":[rnd(val) for val in ys],
        "absolute_pole_intensities_compatible_with_all_bins":[rnd(val) for val in strengths],
        "orthogonal_pole_intensity_for_each_example":[rnd(val) for val in invisible],
        "rank_of_exact_affine_numerator_scan":int(np.linalg.matrix_rank(columns)),
        "printed_table_born_rank2_identity_relative_defect_from_vp_only_all_nine":
            rnd(max(sigma_vp)),
        "same_quantity_3682p8_to_3686p5_only":rnd(max(sigma_vp[3:7])),
        "psi2_total_residue_real_imag_from_rounded_published_solutions":
            [[rnd(val.real),rnd(val.imag)] for val in residues],
        "psi2_high_to_low_branching_ratio_from_moduli_squared":rnd(abs(residues[1]/residues[0])**2),
        "psi2_published_high_to_low_branching_ratio":rnd(bf_minus/bf_plus),
        "psi2_max_tag_absolute_error_to_separate_expanded_two_width_boxes_units_1e5":rnd(gap/2),
        "jpsi_tag_standard_error_units_1e4":rnd(sigma_tag),
        "jpsi_raw_direct_minus_tag_units_1e4":rnd(delta),
        "jpsi_raw_difference_in_quadrature_widths_conditional":rnd(delta/scale),
        "jpsi_two_corrected_branches_distance_to_tag_in_quadrature_widths":
            [rnd((val-central_tag)/scale) for val in [3.22,3.50]],
        "jpsi_needed_direct_total_error_at_fixed_central_3width_design_units_1e4":
            rnd(math.sqrt((delta/3)**2-sigma_tag**2))
    }


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    data=execute()
    wire=json.dumps(data,indent=2)+"\n"
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        assert json.loads(path.read_text(encoding="utf8"))==data
    else:
        path.write_text(wire,encoding="utf8")
    print("1933 independent",hashlib.sha256(wire.encode()).hexdigest()[:12])
