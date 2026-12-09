"""Matched-source electron recoil windows and gallium response, GALLEX Cr2."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))


def kernel(energy, gl, gr, me, a, b, resolution=0):
    tmax = 2*energy**2/(me+2*energy)
    if resolution == 0:
        stop = min(b, tmax)
        if a >= stop:
            return 0.
        def primitive(t):
            return ((gl**2+gr**2)*t - (gr**2/energy+me*gl*gr/(2*energy**2))*t**2
                    + gr**2*t**3/(3*energy**2))
        return primitive(stop)-primitive(a)
    # Gauss-Legendre integrates the response through true endpoint, including migrations.
    absc, weights = np.polynomial.legendre.leggauss(100)
    t = (absc+1)*tmax/2
    width = resolution*np.sqrt(t)
    probability = np.array([.5*(math.erfc((a-v)/(math.sqrt(2)*s))-
                                  math.erfc((b-v)/(math.sqrt(2)*s))) for v,s in zip(t,width)])
    shape = gl**2+gr**2*(1-t/energy)**2-me*t*gl*gr/energy**2
    return tmax/2 * float(weights @ (shape*probability))


def fmt(v):
    return np.asarray(v).tolist()


def compute():
    p = load("inputs.json")
    source, old = load(p["old"]), load(p["old_results"])
    c = p["conditions"]
    E = np.array(p["lines_keV"])/1000
    w = np.array(p["line_prob"])
    assert abs(w.sum()-1)<1e-14
    me = c["m_e_MeV"]
    sw = c["sin2w"]
    k = (2/math.pi)*(c["gf_GeV_m2"]/1e6)**2*me*(c["hbarc_GeV_cm"]*1e3)**2
    windows = np.array([*p["train_keV"], p["holdout_keV"]])/1000
    x = np.array(c["point"])
    pure_e = np.array([1,0,1,0])
    activity = source["v_BNL"][1][0]*1e15
    half_life = source["half_life_days"]
    delay = source["second_runs"][0][0]
    time = source["days_to_s"]*half_life/math.log(2)*2**(-delay/half_life)*.5
    column = c["number_density_electrons_cm3"]*source["mean_path_nominal_cm"]
    exposure = time*activity*column
    out = {}
    for name, resolution in [("sharp",0),("Gaussian_design_response",c["toy_sqrtE_resolution"])]:
        M = np.zeros((5,4))
        for i,(a,b) in enumerate(windows):
            for line, energy in enumerate(E):
                for flavor, gl in enumerate([sw+.5,sw-.5]):
                    col = 2*(line//2)+flavor
                    M[i,col] += w[line]*k*kernel(energy, gl, sw, me, a, b, resolution)
        m = exposure*M
        ref = m @ pure_e
        y = m @ x
        A = m/ref[:,None]
        B = A[:4]
        inv = np.linalg.inv(B)
        hold_weights = A[4]@inv
        assert np.max(abs(inv@(y/ref)[:4]-x))<1e-11
        sensitivity = np.abs(inv).sum(axis=1)*c["row_error_fraction_unosc"]
        sigma_y = np.sqrt(y[:4])/ref[:4]
        one_sigma = np.linalg.norm(inv*sigma_y,axis=1)
        alt = x.copy()
        d = c["low_active_probe_delta"]
        alt[3] += d
        alt[2] -= d*m[0,3]/m[0,2]
        ya = m@alt
        frac = (ya-y)/y
        # D(P_mu||P_mu') for complete five-bin independent Poisson data.
        kl = float(y@(frac-np.log1p(frac)))
        assert max(abs(x[0:2]-alt[0:2]))==0 and alt[2]+alt[3]<1
        out[name] = {"weighted_bin_cross_sections_cm2":fmt(M), "pure_e_expected_bins":fmt(ref),
                     "point_expected_bins":fmt(y),"bin_ratios_to_pure_e":fmt(y/ref),
                     "singular_values_row_normalized":fmt(np.linalg.svd(B,compute_uv=False)),
                     "train_rank":int(np.linalg.matrix_rank(B)),
                     "worst_component_errors_for_0p1pct_rows":fmt(sensitivity),
                     "poisson_linear_estimator_standard_devs":fmt(one_sigma),
                     "exposure_factor_for_unconstrained_all_std_le_0p1":max(one_sigma)**2/.1**2,
                     "holdout_from_training_ratio_weights":fmt(hold_weights),
                     "held_ratio_error_under_train_budget":np.abs(hold_weights).sum()*c["row_error_fraction_unosc"],
                     "alternative":fmt(alt),"alternative_minus_point_counts":fmt(ya-y),
                     "poisson_joint_KL":kl, "equal_prior_error_bound_below":max(0.,(1-math.sqrt(kl/2))/2)}
    f = (w*np.array(p["ga_relative_shape"])); f /= f.sum()
    g = f[:2].sum()*x[0]+f[2:].sum()*x[2]
    ge_ratio = old["source_2"]["ge_over_daughter"]
    rbox = old["source_2"]["ge_over_daughter_box"]
    # Alternative at fixed A and identical w_j p_j for every ES/capture bin,
    # while the initial branching fraction changes.
    branch_orig = w[2:].sum()
    wb = old["source_2"]["branch_box"]
    branch_alt = .1015
    scale = np.array([(1-branch_orig)/(1-branch_alt)]*2+[branch_orig/branch_alt]*2)
    branch_point = x*scale
    assert branch_point[:2].sum()<1 and branch_point[2:].sum()<1
    daughter_common = 69.2
    tol = source["v_BNL"][1][1]
    gamma_obs, gamma_err = source["gamma_Karlsruhe"][1]
    gamma_values = [daughter_common*branch/source["historical_gamma_prob"]
                    for branch in (branch_orig,branch_alt)]
    assert all(abs(gamma_obs-v)<gamma_err for v in gamma_values)
    assert abs(daughter_common-source["v_BNL"][1][0])<tol
    for row in out.values():
        cross=np.array(row["weighted_bin_cross_sections_cm2"])
        no_mix=cross@pure_e
        other=cross@np.array([0,1,0,1])/no_mix
        row["equal_nominal_Ge_alternatives_ES_ratios"]={
            "all_active_e_and_reduced_Ga":fmt(np.ones(len(cross))),
            "energy_independent_e_to_sterile":fmt(np.full(len(cross),ge_ratio)),
            "loss_reallocated_to_other_active":fmt(ge_ratio+(1-ge_ratio)*other)}
        normed=cross/no_mix[:,None]
        weights=np.array([f[:2].sum(),0,f[2:].sum(),0])@np.linalg.inv(normed[:4])
        row["capture_fold_row_weights"]=fmt(weights)
        row["capture_fold_error_for_0p1pct_rows"]=float(np.abs(weights).sum()*c["row_error_fraction_unosc"])
    return {"line_Tmax_keV":fmt(1000*2*E**2/(2*E+me)), "exposure_electrons_per_cm2":exposure,
            "effective_source_time_s_EOB":time, "point_order":["eH","xH","eL","xL"],
            "spectrometers":out, "capture_shape_transfer":{"energy_group_weights":[f[:2].sum(),f[2:].sum()],
                "survival_fold":g,"conditional_ga_scale_from_GALLEX_Cr2":ge_ratio/g,
                "conditional_scale_printed_rate_only_box":[z/g for z in rbox]},
            "source_branch_same_products":{"common_V_activity_for_branch_box_example_PBq":daughter_common,"implied_gamma_activity_PBq":gamma_values,"wL_old":branch_orig,"wL_other":branch_alt,
                "rescaled_flavors":fmt(branch_point), "unchanged_products":fmt(x*np.array(
                    [1-branch_orig]*2+[branch_orig]*2))}}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    elif isinstance(a,str):
        assert a==b
    else:
        assert math.isclose(a,b,rel_tol=5e-9,abs_tol=1e-12 if abs(b)>1e-25 or b==0 else 1e-54),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=compute()
    if parser.parse_args().check:
        compare(result,load("results.json"))
        print("PASS 3728 two-group flavor ranks, error amplification, recoil holdout, gallium normalization")
    else:
        print(json.dumps(result,indent=2))