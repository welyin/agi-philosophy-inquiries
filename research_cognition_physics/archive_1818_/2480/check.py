"""Same-atom mode transmission vs the actual quadrature readout of the MZI."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def power_phase(a, x):
    return 1 - a / (1 - 1j * x)


def mono_predictions(scattering, width, center):
    a = scattering / 2
    T0 = (1-a)**2
    dx = width * math.sqrt(1-a) / 2
    phi = math.degrees(math.asin(a / (2-a)))
    return T0, math.sqrt(T0), phi, center-dx, center+dx


def apparent(T, t0, mu, E):
    return mu/E * math.sqrt(max(0.0, (1-T)*(T-t0)/T))


def run(data):
    measured = data["as_printed"]
    cfg = data["illustrative_settings"]
    sc = measured["R_sc"]
    width = measured["FWHM_MHz"]
    center = measured["center_MHz"]
    t0, tstar, phi, left, right = mono_predictions(sc, width, center)
    E = 1-t0
    a = sc/2
    T = cfg["transmission_for_reciprocal_holdout"]
    paired = t0/T
    sin_phi = apparent(T, t0, a, E)
    np.testing.assert_allclose(sin_phi, apparent(paired, t0, a, E))
    t = power_phase(a, math.sqrt(1-a))
    np.testing.assert_allclose([abs(t)**2, abs(np.angle(t))*180/np.pi],[tstar,phi])
    x_points = [math.sqrt((T-t0)/(1-T)), math.sqrt((paired-t0)/(1-paired))]
    np.testing.assert_allclose([abs(power_phase(a,x))**2 for x in x_points], [T, paired])
    # Extinction curve stays exactly fixed across a mixture of coupling strengths.
    a_hi = cfg["max_amplitude_for_alternate_ensembles"]
    q = E / (a_hi * (2-a_hi))
    mu = q*a_hi
    def mixed_mu_check(x):
        modes = power_phase(np.array([0., a_hi]), x)
        Tmix = (1-q)*abs(modes[0])**2+q*abs(modes[1])**2
        mean = (1-q)*modes[0]+q*modes[1]
        np.testing.assert_allclose(Tmix,abs(power_phase(a,x))**2)
        np.testing.assert_allclose(abs(mean.imag)/math.sqrt(Tmix),apparent(Tmix,t0,mu,E),atol=1e-10)
        return Tmix-abs(mean)**2
    checks = [mixed_mu_check(x) for x in (0., 0.9, 1.4, 4.3)]
    # Correlate coupling with signed Stark displacement and match the full fitted linewidth.
    h = measured["natural_FWHM_MHz"]/2
    b = width/2-h
    C = E*(h+b)/h
    def efficiency(alpha):
        return alpha * (2-alpha)
    A_lo = 1 / (2/C-1/efficiency(a_hi))
    a_lo = 1 - math.sqrt(1-A_lo)
    angles = (np.arange(cfg["quadrature_angles_for_numerical_verification"])+0.5)
    angles = (angles/len(angles)-0.5)*np.pi
    offsets = b * np.tan(angles)  # Cauchy density becomes a uniform angle.
    max_resid = 0.0
    phases = []
    for sign in (-1,1):
        couplings = np.where(sign*offsets>0, a_hi, a_lo)
        weights = C/efficiency(couplings)
        np.testing.assert_allclose(np.mean(weights), 1)
        for detuning in (-4.5,-2.1,0,1.7,4.3,9.0):
            ts = power_phase(couplings, (detuning-offsets)/h)
            profile = np.mean(weights*abs(ts)**2)
            expected = 1 - E/(1+(detuning/(h+b))**2)
            max_resid=max(max_resid,abs(profile-expected))
            if detuning==0:
                phases.append(math.asin(np.mean(weights*ts).imag/math.sqrt(profile))*180/np.pi)
    expected_im = C*h*(1/(2-a_hi)-1/(2-a_lo))*b*math.log(h/b)/(math.pi*(h*h-b*b))
    expected_deg = math.degrees(math.asin(expected_im/math.sqrt(t0)))
    assert max_resid < 1e-10
    np.testing.assert_allclose(phases, [-expected_deg, expected_deg],rtol=2e-8,atol=1e-9)
    boxes = [mono_predictions(sc+ix*measured["R_sc_error"],width+iy*measured["FWHM_error_MHz"],
               center+iz*measured["center_error_MHz"]) for ix,iy,iz in itertools.product((-1,1),repeat=3)]
    def rounded(x):
        return round(float(x),10)
    def bounds(i):
        values = [row[i] for row in boxes]
        return [rounded(min(values)),rounded(max(values))]
    def floats(seq):
        return [rounded(x) for x in seq]
    return {
        "round":2480,
        "from_blocked_arm_transmission_fit_only": {
            "on_resonance_T":rounded(t0),"T_at_phase_extremum":rounded(tstar),
            "maximum_abs_phase_deg":rounded(phi),"extremum_frequencies_MHz":floats([left,right]),
            "nominal_undercoupled_fit_rectangle_Tstar":bounds(1),"nominal_fit_rectangle_phase_deg":bounds(2),
            "nominal_fit_rectangle_extremum_frequencies_MHz":[bounds(3),bounds(4)],
            "stationary_focusing_estimate_exact_phase_deg":rounded(mono_predictions(measured["geometric_R_sc_estimate"],width,center)[2]),
        },
        "reciprocal_T_holdout":{
            "intensities":floats([T,paired]),"static_absolute_phase_deg":rounded(math.degrees(math.asin(sin_phi))),
            "positive_dimensionless_detunings":floats(x_points),"same_abs_phase_even_at_random_strength_fixed_center_width":True},
        "fluctuating_strength_same_full_T":{
            "Bernoulli_high_weight":rounded(q),"mean_strength":rounded(mu),
            "predicted_quadrature_peak_deg":rounded(math.degrees(math.asin(mu/(1+math.sqrt(t0))))),
            "sharp_phase_range_deg_under_0_to_1":[rounded(phi),rounded(math.degrees(math.asin(E/(1+math.sqrt(t0)))))],
            "resonance_incoherent_intensity_fraction":rounded(checks[0])},
        "same_full_Lorentzian_with_correlated_shift":{
            "strength_low_high":floats([a_lo,a_hi]),"Cauchy_scale_shift_MHz":rounded(b),
            "normalized_imaginary_mean_at_center_magnitude":rounded(expected_im),
            "opposite_apparent_center_phases_deg":floats([-expected_deg,expected_deg]),
            "quadrature_vs_analytic_max_power_error_below_1e_10":True},
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    result = run(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    out = (json.dumps(result,indent=2,ensure_ascii=False)+"\n").encode()
    store = HERE/"results.json"
    if args.check:
        if json.loads(store.read_text(encoding="utf-8"))!=result:
            raise SystemExit("Recomputation differs")
    else:
        store.write_bytes(out)
    print(hashlib.sha256(out).hexdigest()[:12])
