"""Conditional aperture test, finite-field lens ambiguity and a projected-virial check."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def aperture_test(cfg):
    early = cfg["smith_lucey_2013"]
    late = cfg["collett_2018"]
    model = cfg["analysis"]
    v, dv = early["VIMOS_sigma_km_s"], early["VIMOS_repeatability_km_s"]
    m, dm = late["MUSE_central_sigma_km_s"], late["MUSE_error_km_s"]
    radius = late["Einstein_radius_arcsec"]
    coeff = (2 * math.pi * (1 + model["adopted_gamma_for_SIS"]) *
             cfg["units"]["arcsec_per_rad"] / early["Ds_over_Dls"] /
             cfg["units"]["c_km_s"] ** 2)
    predicted = coeff * v ** 2
    e = model["trial_independent_velocity_scale_bound"]
    widths = []
    for k in model["k_widths"]:
        v_lo, v_hi = v - k*dv, v + k*dv
        m_lo, m_hi = m - k*dm, m + k*dm
        threshold = max(0, (m_lo - v_hi) / (m_lo + v_hi))
        true_sigma_touch = (m_lo + v_hi) / 2
        assert math.isclose(true_sigma_touch*(1-threshold), v_hi)
        assert math.isclose(true_sigma_touch*(1+threshold), m_lo)
        widths.append(dict(k=k, required_fractional_scale_bound=threshold,
                           sigma_at_first_contact_km_s=true_sigma_touch,
                           VIMOS_true_interval_km_s=[v_lo/(1+e), v_hi/(1-e)],
                           MUSE_true_interval_km_s=[m_lo/(1+e), m_hi/(1-e)],
                           conditional_slope_ratio_lower=(m_lo/(1+e))/(v_hi/(1-e)),
                           true_sigma_gap_lower_km_s=m_lo/(1+e)-v_hi/(1-e),
                           predicted_radius_interval_arcsec=[
                               coeff*(v_lo/(1+e))**2, coeff*(v_hi/(1-e))**2]))
    assert widths[-1]["true_sigma_gap_lower_km_s"] > 14
    return dict(SIS_from_VIMOS_arcsec=predicted,
                sigma_required_by_HST_if_SIS_km_s=math.sqrt(radius/coeff),
                fractional_shortfall_relative_to_prediction=(predicted-radius)/predicted,
                central_velocity_gap_km_s=m-v, width_tests=widths)


def deflection(theta):
    x, y = theta
    norm = math.sqrt(0.08**2 + x*x + 1.4*y*y)
    return (0.8*x/norm+0.04*x, 1.12*y/norm-0.04*y)


def two_plane_test(cfg):
    gamma = cfg["collett_2018"]["final_gamma"]
    delta = cfg["collett_2018"]["final_error_68"]
    h = cfg["analysis"]["sheet_plane_geometry"]
    kappa = cfg["analysis"]["sample_sheet_convergence"]
    t = (1-kappa)/(1-h*kappa)
    alternative = (1+gamma)*t-1
    d = delta/(1+gamma)
    threshold = d/(1-h+h*d)
    assert math.isclose((1+gamma)*(1-(1-threshold)/(1-h*threshold)), delta)
    # A finite circular disk of radius 3 contains every tested intersection.
    # Verify the vector mapping on a non-circular galaxy and off-axis rays.
    count = 0
    max_error = 0.
    for i in range(-8,9):
        for j in range(-8,9):
            ray = (i/6,j/6)
            alpha = deflection(ray)
            beta = [x-a for x,a in zip(ray,alpha)]
            plane = [x-h*t*a for x,a in zip(ray,alpha)]
            assert math.hypot(*plane) < 3
            alt = [x-t*a-kappa*p for x,a,p in zip(ray,alpha,plane)]
            max_error = max(max_error, *(abs(y-(1-kappa)*b) for y,b in zip(alt,beta)))
            count += 1
    assert max_error < 2e-15 and alternative < gamma-delta
    return dict(slip_multiplier_for_one_plus_gamma=t, alternative_gamma=alternative,
                gamma_shift=alternative-gamma, unknown_source_linear_scale=1-kappa,
                unknown_source_area_ratio=(1-kappa)**2,
                min_sheet_kappa_for_one_published_width_at_given_h=threshold,
                verification_rays=count, verified_max_mapping_error_below=2e-15)


def virial_test(cfg):
    b = cfg["analysis"]["plummer_b_over_a"]
    shells = cfg["analysis"]["shell_radii_over_a"]
    def k(x):
        return (1+x*x)**(-1.5)/3
    def w(x):
        return 1 if x<=b else 1-math.sqrt(1-(b/x)**2)
    r0, r1 = shells
    m1 = k(r0)/k(r1)
    assert math.isclose(k(r0), k(r1)*m1)
    optical_ratio = w(r1)*m1/w(r0)
    return dict(radii_over_a=shells, k_times_a=[k(x) for x in shells],
                cylinder_response=[w(x) for x in shells], equal_virial_shell_mass_ratio=m1,
                fixed_slip_lens_response_ratio=optical_ratio)


def rounded(x):
    if isinstance(x,float):
        return float(format(x,".11g"))
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    return x


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args=ap.parse_args()
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    result=rounded(dict(apertures=aperture_test(cfg), two_plane=two_plane_test(cfg),
                        projected_virial=virial_test(cfg)))
    raw=(json.dumps(result,indent=2,sort_keys=True)+"\n").encode()
    dest=HERE/"results.json"
    if args.check:
        assert json.loads(dest.read_bytes())==result, "Stored results differ"
    else:
        dest.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])


if __name__ == "__main__":
    main()
