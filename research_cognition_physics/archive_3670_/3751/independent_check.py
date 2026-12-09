"""Independent 3751 check; no notebook, NumPy, or figure extraction required."""
import argparse
import itertools
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def harmonic(d, gap, radius, samples):
    z = gap + radius
    vals = []
    for j in range(samples):
        theta = 2*math.pi*j/samples
        force = 0.
        for k in range(d["masses"]):
            angle = theta+2*math.pi*k/d["masses"]
            dx = radius*math.sin(angle)
            dz = z-radius*math.cos(angle)
            force += dz/(dx*dx+dz*dz)**1.5
        vals.append(force*math.cos(3*theta))
    return 2*d["known_G_SI"]*d["brass_kg_each"]*math.fsum(vals)/samples


def series_bounds(d, gap, radius):
    z = gap+radius
    u2 = (radius/z)**2
    base = 2*d["masses"]*d["known_G_SI"]*d["brass_kg_each"]*1.25*radius**3/z**5
    return base, base/(1-u2)


def far_gap(d, radius, tolerance):
    lo, hi = 0.01, 25.
    for _ in range(65):
        mid=(hi+lo)/2
        if series_bounds(d,mid,radius)[1] > tolerance:
            lo = mid
        else:
            hi = mid
    return hi


def signed_readouts(gp, gr, ap, ar):
    return [gp-ap, ar-gr, ap-ar]


def calculate(d):
    m = d["probe_kg"]
    center = d["center_gap_m"]
    asd = d["reported_effective_force_ASD_N_rtHz"]*1e18
    tol = d["target_absolute_force_uncertainty_aN"]*1e-18/m
    samples = 1024
    geometry = []
    for radius, b in itertools.product(d["example_radii_m"], d["baseline_m"]):
        gaps = [center-b,center,center+b]
        f = []
        for h in gaps:
            g = harmonic(d,h,radius,samples)
            assert abs(harmonic(d,h,radius,samples//2)/g-1)<1e-10
            lower,upper=series_bounds(d,h,radius)
            assert lower <= g <= upper
            f.append(m*g*1e18)
        difference = f[1]-f[2]
        curvature = f[0]-2*f[1]+f[2]
        geometry.append({
            "wheel_radius_m":radius,"baseline_m":b,"site_force_harmonics_aN":f,
            "near_minus_far_over_one_baseline_aN":difference,
            "positive_second_difference_aN":curvature,
            "normalized_first_difference":difference/f[1],
            "normalized_second_difference":curvature/f[1],
            "conditional_known_phase_SNR1_time_hours_two_site":2*(asd/difference)**2/3600,
            "conditional_known_phase_SNR1_time_hours_three_site":6*(asd/curvature)**2/3600})
    cutoff = math.sqrt(2*d["known_G_SI"]*d["brass_kg_each"]*d["masses"]/tol)
    # Test the common-acceleration ambiguity and recovery when differential metrology is supplied.
    s0 = signed_readouts(23.,13.,-7.,5.)
    s1 = signed_readouts(31.,21.,1.,13.)
    assert s0==s1 and sum(s0)==10.
    # Under an unmeasured affine platform acceleration, two platform samples and
    # the central particle signal retain the second difference of the gravity.
    field, support = [3.,1.,2.],[4.,5.,6.]
    combo = lambda g, a: (g[0]-a[0])-2*(g[1]-a[1])+(g[2]-a[2])
    assert combo(field,support) == field[0]-2*field[1]+field[2]
    return {"source_model": d["source_model"], "synthetic_geometry":geometry,
            "radius_free_one_sided_fractional_drop_upper_bounds":
               {str(b):1-(center/(center+b))**5 for b in d["baseline_m"]},
            "far_reference_for_1aN_equivalent": {
                "allowable_acceleration_m_s2":tol, "range_amplitude_fm_at_26_7Hz":tol/(2*math.pi*d["f_Hz"])**2*1e15,
                "distance_to_every_mass_element_rough_bound_m":cutoff,
                "sufficient_gap_above_highest_mass_in_symmetric_model_m":
                   {str(r):far_gap(d,r,tol) for r in d["example_radii_m"]}},
            "common_gauge_readouts_in_arbitrary_acceleration_units":s0}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    inputs=json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8"))
    results=calculate(inputs)
    rpath=HERE/"independent_results.json"
    if args.check:
        assert results==json.loads(rpath.read_text(encoding="utf-8"))
        print("3751 independent OK")
    else:
        rpath.write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
