"""Muon radii and intrinsic Q in a uniform axial ellipsoid. Distances in fm."""
import argparse
import itertools
import json
from math import pi, sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def inverse_increasing(func, target, low, high):
    assert func(low) <= target <= func(high)
    for _ in range(48):
        mid = (low + high) / 2
        if func(mid) < target:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def radial_ball(radius, k, alpha):
    # Normalized radial integral, exponentially convergent for alpha*r < 2 here.
    term = np.ones_like(radius)
    integral = term / (3+k)
    for j in range(1,21):
        term = term*(-alpha*radius/j)
        integral = integral + term/(3+k+j)
    return 3*radius**k * integral


def radius_squared(s,q,z2):
    return (5/3)*s+(5/6)*(3*z2-1)*q


def quartic(s,q):
    return (25*s*s+5*q*q)/21


def analyze(data, degree=32):
    mu = data["muonic"]
    ref = data["muonic_absolute"]
    Z = data["Z"]
    barns = data["fm2_per_barn"]
    q = np.array(mu["intrinsic_Q0_over_e_in_b"])*barns/Z
    C = np.polynomial.legendre.leggauss(degree)
    # Split at the ray where the coefficient of q changes sign.
    split = 1/sqrt(3)
    unit = (C[0]+1)/2
    z2 = np.r_[split*unit, split+(1-split)*unit]**2
    weights = np.r_[split*C[1], (1-split)*C[1]]/2
    k1 = (ref["k"],ref["alpha_per_fm"])
    k2 = (mu["difference_k"],mu["difference_alpha_per_fm"])

    def avg(s,q,kernel):
        return float(weights@radial_ball(np.sqrt(radius_squared(s,q,z2)),*kernel))

    def sphere_inverse(target,kernel):
        return inverse_increasing(lambda r:radial_ball(r,*kernel),target,4,10)

    def s_inverse(rb,q,kernel):
        return inverse_increasing(lambda s:avg(s,q,kernel),radial_ball(rb,*kernel),20,40)

    def solve(rb,dr,q1,q2):
        s1 = s_inverse(rb,q1,k1)
        ref_in_second_kernel = sphere_inverse(avg(s1,q1,k2),k2)
        s2 = s_inverse(ref_in_second_kernel + dr,q2,k2)
        return s1,s2,ref_in_second_kernel

    rb = ref["equivalent_radius_fm"]
    dr = mu["equivalent_radius_176_minus_174_fm"]
    s1,s2,rb2 = solve(rb,dr,q[2],q[3])
    delta = quartic(s2,q[3])-quartic(s1,q[2])
    # An independent electronic photon, tested with one calibrated leading response.
    photon = data["electronic_Kalpha1"]
    s172=s_inverse(rb2-mu["reference_minus_172_radius_difference_fm"],q[1],k2)
    relative_s=(s2-s1)/(s1-s172)
    predicted=relative_s*photon["training_172_minus_174_meV"]
    xray_case={"calibration_s_174_minus_172_fm2":s1-s172,
        "test_s_176_minus_174_fm2":s2-s1,"ratio_of_s_steps":relative_s,
        "predicted_174_minus_176_meV":predicted,
        "observed_minus_pred_meV":photon["test_174_minus_176_meV"]-predicted,
        "one_width_predicted_meV_varying_only_calibration_photon":[predicted-relative_s*photon["training_width_meV"],
                                                                  predicted+relative_s*photon["training_width_meV"]]}
    response = {}
    for key,widths in [("one_stat_width",mu["statistical_b"][2:]),
            ("model_inclusive_width",[mu["model_inclusive_width_individual_b"]]*2)]:
        q_width = np.array(widths)*barns/Z
        radius_width = sum(ref["two_listed_halfwidths_fm"])
        dr_width = mu["delta_radius_width_fm"]
        corner_values = []
        for ss in itertools.product((-1,1),repeat=4):
            p1,p2 = q[2:] + q_width * ss[2:]
            s_low,s_high,_ = solve(rb+ss[0]*radius_width,dr+ss[1]*dr_width,p1,p2)
            corner_values.append(quartic(s_high,p2)-quartic(s_low,p1))
        deformation_range = [(5/21)*((q[3]+sign*q_width[1])**2-(q[2]-sign*q_width[0])**2)
                             for sign in (-1,1)]
        response[key]={"16_corner_sensitivity_delta_m4_fm4":[min(corner_values),max(corner_values)],
                       "exact_deformation_term_box_fm4":deformation_range}
    xray_ends=[]
    for ss in itertools.product((-1,1),repeat=6):
        qw=mu["model_inclusive_width_individual_b"]*barns/Z
        ds=dr+ss[1]*mu["delta_radius_width_fm"]
        qt=q[1:]+qw*np.array(ss[3:])
        sa,sb,rx=solve(rb+ss[0]*sum(ref["two_listed_halfwidths_fm"]),ds,qt[1],qt[2])
        target172=rx-mu["reference_minus_172_radius_difference_fm"]-ss[2]*mu["reference_minus_172_width_fm"]
        sc=s_inverse(target172,qt[0],k2)
        gain=(sb-sa)/(sa-sc)
        for sign in (-1,1):
            xray_ends.append(gain*(photon["training_172_minus_174_meV"]+sign*photon["training_width_meV"]))
    xray_case["128_corner_sensitivity_with_listed_wide_nuclear_inputs_and_training_readout_meV"] = [
        min(xray_ends),max(xray_ends)]
    # A safe enclosure across the whole wide box, independent of monotonicity in q.
    # Each angular ray has squared outer radius affine in q and increasing in s.
    qw = mu["model_inclusive_width_individual_b"]*barns/Z
    def bounded_mean(s,qcentral,kernel,upper):
        ra=radius_squared(s,qcentral-qw,z2)
        rb_=radius_squared(s,qcentral+qw,z2)
        envelope=np.maximum(ra,rb_) if upper else np.minimum(ra,rb_)
        return float(weights@radial_ball(np.sqrt(envelope),*kernel))
    def s_bound(rb_,qc,kernel,upper):
        return inverse_increasing(lambda s:bounded_mean(s,qc,kernel,not upper),
                                  radial_ball(rb_,*kernel),20,40)
    dr_w=mu["delta_radius_width_fm"]
    rb_w=sum(ref["two_listed_halfwidths_fm"])
    first=[]; second=[]
    for direction in (-1,1):
        upper=direction>0
        sx=s_bound(rb+direction*rb_w,q[2],k1,upper)
        first.append(sx)
        rmid=sphere_inverse(bounded_mean(sx,q[2],k2,upper),k2)
        second.append(s_bound(rmid+dr+direction*dr_w,q[3],k2,upper))
    enclosure = [quartic(second[0],q[3]-qw)-quartic(first[1],q[2]+qw),
                 quartic(second[1],q[3]+qw)-quartic(first[0],q[2]-qw)]
    # Positive spherical additions to only the heavier charge density.
    radii=np.array(data["radial_counterexample_ball_radii_fm"])
    rows=np.array([np.ones(4),3*radii**2/5,radial_ball(radii,*k2)])
    vector=np.linalg.svd(rows,full_matrices=True)[2][-1]
    vector=vector/np.max(np.abs(vector))
    if vector@(radii**4)<0:
        vector=-vector
    a2=radius_squared(s2,q[3],0)
    c2=radius_squared(s2,q[3],1)
    assert np.max(radii)<sqrt(min(a2,c2))
    base=3/(4*pi*a2*sqrt(c2))
    max_increment=sum(abs(vector)*3/(4*pi*radii**3))
    amplitude=0.5*base/max_increment
    counter_delta=amplitude*(vector@(3*radii**4/7))
    assert np.max(abs(rows@vector))<1e-11 and counter_delta>0
    cou=data["coulomb"]
    ports=[]
    factor2=sqrt(5/(16*pi))
    factor4=sqrt(9/(4*pi))*15/(28*Z)
    for j,A in enumerate(cou["A"]):
        Q=mu["intrinsic_Q0_over_e_in_b"][mu["A"].index(A)]
        e2=cou["E2_reduced_0_to_2_eb"][j]
        e4=cou["E4_reduced_positive_solution_e_b2"][j]
        ports.append({"A":A,"mu_to_E2_eb":factor2*Q,"observed_E2_minus_pred_eb":e2-factor2*Q,
                      "mu_to_uniform_E4_e_b2":factor4*Q**2,
                      "Coulomb_E2_to_uniform_E4_e_b2":factor4*(e2/factor2)**2,
                      "observed_positive_E4_e_b2":e4})
    return {"174_barrett_radius_in_difference_kernel_fm":rb2,"central_s_fm2":[s1,s2],
       "central_model_rms_fm":[sqrt(s1),sqrt(s2)],"central_m4_fm4":[quartic(s1,q[2]),quartic(s2,q[3])],
       "delta_m4_fm4":delta,"size_term_fm4":25*(s2**2-s1**2)/21,
       "deformation_term_fm4":5*(q[3]**2-q[2]**2)/21,"sensitivity":response,
       "leading_electronic_Kalpha1_holdout":xray_case,
       "wide_whole_box_integrated_ray_envelope_fm4":enclosure,
       "rotor_ports":ports,"counterexample_ball_coefficients":vector.tolist(),
       "counterexample_dimensionless_amplitude":amplitude,"counterexample_density_min_fraction_of_central":0.5,
       "counterexample_plus_minus_m4_change_fm4":counter_delta,
       "counterexample_preserved_moments_residual":(amplitude*(rows@vector)).tolist()}


def same(first,second):
    if isinstance(first,dict):
        return first.keys()==second.keys() and all(same(first[k],second[k]) for k in first)
    if isinstance(first,list):
        return len(first)==len(second) and all(same(a,b) for a,b in zip(first,second))
    return bool(np.isclose(first,second,rtol=1e-8,atol=2e-9))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    opts=parser.add_mutually_exclusive_group()
    opts.add_argument("--check",action="store_true")
    opts.add_argument("--write",action="store_true")
    args=parser.parse_args()
    data=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    result=analyze(data)
    comparison=analyze(data,64)
    assert same(result,comparison)
    if args.check:
        assert same(result,json.loads((HERE/"results.json").read_text(encoding="utf-8")))
        print("2925 model and stored results agree")
    elif args.write:
        (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    else:
        print(json.dumps(result,indent=2,allow_nan=False))
