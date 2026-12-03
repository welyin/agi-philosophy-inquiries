"""Independent hydrostatic/shear and Born-rule checks. All prospective inputs labelled."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
H = 6.62607015e-34
C = 299792458.
HC_CM = H*C*100


def conditional_y(delta_cm, tau_ps):
    return math.sin(math.pi*C*100*delta_cm*tau_ps*1e-12)**2


def imperfect_preparation(ideal, epsilon):
    # Measurement-axis angle from input x; pure states at both ends achieve the extrema.
    center = math.asin(math.sqrt(ideal))
    radius = math.asin(math.sqrt(epsilon))
    return [math.sin(max(0.,center-radius))**2,
            math.sin(min(math.pi/2,center+radius))**2]


def compute():
    wn, slope, bulk = 1332.5, 2.83, 446.
    local = slope*bulk/wn
    gamma_box = [(slope-.01)*(bulk-1)/(wn+.3), (slope+.01)*(bulk+1)/(wn-.3)]
    assert gamma_box[0] < local < gamma_box[1]
    # Raman amplitude vector for z-polarized input, two transverse outputs +/-.
    ein = (0.,0.,1.)
    raman, expectations = {}, {}
    for sign in (-1,1):
        eout = [1/math.sqrt(2),sign/math.sqrt(2),0.]
        basis = [[1,2],[2,0],[0,1]]
        a = [ein[i]*eout[j]+ein[j]*eout[i] for i,j in basis]
        assert abs(sum(x*x for x in a)-1) < 1e-14
        raman[str(sign)] = a
        expectations[str(sign)] = -2*a[0]*a[1]
        assert abs(expectations[str(sign)]+sign) < 1e-14
    ps, lifetime = 2., 3.9
    delta = 1/(6*C*100*ps*1e-12)
    ideal = conditional_y(delta,ps)
    assert abs(ideal-.25) < 1e-14
    # Unlike a signed force, the cross-polarized beat is even in the splitting.
    assert abs(conditional_y(-delta,ps)-ideal) < 1e-14
    epsilon = .01
    limits = imperfect_preparation(ideal,epsilon)
    p_lo = conditional_y(delta-.1,ps-.1)
    p_hi = conditional_y(delta+.1,ps+.1)
    assert (delta+.1)*(ps+.1)*C*100*1e-12 < .5
    enlarged = [imperfect_preparation(p_lo,epsilon)[0],
                imperfect_preparation(p_hi,epsilon)[1]]
    assert enlarged[0] > epsilon
    return {"local_hydrostatic": {
        "wavenumber_cm":wn,"bulk_GPa":bulk,"slope_per_GPa_cm":slope,
        "local_gamma":local,"gamma_box_one_marginal_width":gamma_box,
        "minus_dE_dlogV_J_per_quantum":HC_CM*slope*bulk,
        "dE_dP_m3":HC_CM*slope*1e-9,"across_range_fit_gamma":.97},
        "cubic_shear": {"candidate_raman_vectors_xyz":raman,
                        "force_per_d_for_eps_xy":expectations,
                        "mixed_force_per_d":0,"x_force_mean_per_d":0,"x_force_variance_per_d2":1,
                        "sharp_absolute_force_max_per_abs_d_if_px_point2_py_point5":2*math.sqrt(.2*.5)},
        "side_port_candidate": {"delay_ps":ps, "required_branch_split_cm":delta,
             "p_y_given_surviving_prepared_x":ideal,"common_lifetime_assumed_ps":lifetime,
             "per_initial_true_one_before_detector":ideal*math.exp(-ps/lifetime),
             "initial_fidelity_min":1-epsilon,"conditional_interval":limits,
             "clock_plus_minus_ps_example":.1,"spectral_plus_minus_cm_example":.1,
             "with_widths_and_preparation_interval":enlarged,
             "no_mixing_upper_same_preparation":epsilon},
        "pickard_CVD_comparison": {"CL_split_cm_per_GPa":60,
          "GPa_per_singlet_shift_cm":.552,
          "implied_split_over_shift_same_stress":60*.552}}


def stable(x):
    if isinstance(x,float):
        return float(format(x,".12g"))
    if isinstance(x,list):
        return [stable(v) for v in x]
    if isinstance(x,dict):
        return {k:stable(v) for k,v in x.items()}
    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = json.dumps(stable(compute()),indent=2,sort_keys=True) + "\n"
    path = HERE/"independent_results.json"
    if args.check:
        if path.read_text(encoding="utf-8") != payload:
            raise SystemExit("independent results differ")
    else:
        path.write_text(payload,encoding="utf-8",newline="\n")
    print(hashlib.sha256(payload.encode()).hexdigest()[:12])
