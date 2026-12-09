"""Projection centroid of a moving absorber using pairs of opposed exposures."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def location_case(data, radius, mu, pitch, amplitude, subsamples):
    half = data["half_view_mm"]
    cells = round(2*half/pitch)
    ticks = (np.arange(cells)+.5)*pitch-half
    x,y = np.meshgrid(ticks,ticks, indexing="xy")
    x0,y0 = data["center_mm"]
    shift = round(2*amplitude/pitch)
    assert abs(shift*pitch-2*amplitude) < 1e-12
    assert abs(x0)+radius+amplitude+pitch < half and abs(y0)+radius+pitch < half
    # Enlarge each pixel by half a pitch on each side for every possible
    # subpixel phase around the nominal minus-frame center. Jensen's gap
    # for -log(mean(exp(-A))) is <= (pixel attenuation range)^2 / 8.
    dx = np.abs(x-(x0-amplitude))
    dy = np.abs(y-y0)
    min_d2 = np.maximum(0.,dx-pitch)**2 + np.maximum(0.,dy-pitch)**2
    max_d2 = (dx+pitch)**2+(dy+pitch)**2
    oscillation = 2*mu*(np.sqrt(np.maximum(0.,radius**2-min_d2))
                        -np.sqrt(np.maximum(0.,radius**2-max_d2)))
    integrated_weight = 4*math.pi*mu*radius**3/(3*pitch**2)
    fraction_bias = min(1.,np.sum(oscillation**2)/(8*integrated_weight))
    uniform_centroid_bound = pitch/2 + (2*radius+pitch)*fraction_bias
    # Effective pixel attenuation after a uniform area-integrating detector.
    transmission = np.zeros_like(x)
    offsets = ((np.arange(subsamples)+.5)/subsamples-.5)*pitch
    for dy in offsets:
        for dx in offsets:
            d2 = (x+dx-(x0-amplitude))**2 + (y+dy-y0)**2
            chord = 2*np.sqrt(np.maximum(0.,radius**2-d2))
            transmission += np.exp(-mu*chord)
    transmission /= subsamples**2
    minus = -np.log(transmission)
    plus = np.roll(minus,shift,axis=1)
    # Arbitrary static detector/screen loss, constant within each pixel.
    bg = .3 + .15*np.sin(2.8*x+1.7*y)
    difference = (plus+bg) - (minus+bg)
    def moment(weights):
        return np.sum(weights*difference)
    first = moment(x)
    cx = moment(x*x)/(2*first)
    cy = moment(x*y)/first
    assert np.isclose(first,2*amplitude*np.sum(minus),rtol=1e-11)
    coeffs = ((x*x/2-cx*x)/first, (x*y-cy*x)/first)
    noise = np.exp(plus+bg)+np.exp(minus+bg)
    sigma = [np.sqrt(np.sum(c*c*noise)) for c in coeffs]
    denominator_sd = np.sqrt(np.sum(x*x*noise))/abs(first)
    precision = data["target_sigma_um"]*1e-3
    n_precision = math.ceil((max(sigma)/precision)**2)
    n_counts = math.ceil(data["minimum_expected_counts"]*np.exp(max(np.max(minus+bg),np.max(plus+bg))))
    exposure = max(n_precision,n_counts)
    incident = 2*cells**2*exposure
    return {
        "pitch_um":1000*pitch,"half_shift_um":amplitude*1000,
        "rays_per_view":cells*cells,"effective_centroid_mm":[float(cx),float(cy)],
        "centroid_bias_um":[1e3*(cx-x0),1e3*(cy-y0)],
        "any_subpixel_phase_conservative_coordinate_bias_bound_um":1000*uniform_centroid_bound,
        "photons_per_pixel_phase_for_required_sd_only":n_precision,
        "photons_per_pixel_phase_for_minimal_transmitted_counts":n_counts,
        "registered_photons_per_pixel_phase":exposure,
        "delta_method_axis_sd_um":[1000*s/np.sqrt(exposure) for s in sigma],
        "fractional_denominator_sd":denominator_sd/np.sqrt(exposure),
        "whole_view_incident_photons_two_phases":incident,
        "incident_energy_J":incident*data["energy_keV"]*1000*1.602176634e-19}


def calculate(data):
    old = json.loads((HERE/data["motion_inputs"]).read_text(encoding="utf8"))
    atten = json.loads((HERE/data["previous_attenuation"]).read_text(encoding="utf8"))
    radius = 1000*old["source_radius_m"]
    mu = 1/atten["mean_free_path_mm"]
    settings = [(.005,1000*old["drive_peak_m"]),(.025,.05)]
    fine = [location_case(data,radius,mu,p,a,8) for p,a in settings]
    coarse = [location_case(data,radius,mu,p,a,4) for p,a in settings]
    for row,check in zip(fine,coarse):
        assert np.max(np.abs(np.subtract(row['effective_centroid_mm'],check['effective_centroid_mm']))) < .0001
        assert row["fractional_denominator_sd"] < .01
    # A target that is always stationary is inseparable from arbitrary nonnegative
    # stationary background, even with perfect noiseless phase differences.
    x = np.linspace(-1.,1.,401)
    target = np.exp(-x*x/.03)
    shifted = np.exp(-(x-.04)**2/.03)
    bg = 2.+.1*x
    changed_bg = bg+target-shifted
    assert np.min(changed_bg)>0 and np.max(abs(target+bg-shifted-changed_bg))<1e-14
    return {"location_designs":fine,"fixed_target_counterexample_shift_mm":.04}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(close(v,w) for v,w in zip(a,b))
    return math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-9)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    inp=json.loads((HERE/"position_inputs.json").read_text(encoding="utf8"))
    result=calculate(inp)
    dest=HERE/"position_results.json"
    if args.check:
        assert close(result,json.loads(dest.read_text(encoding="utf8")))
        print("3844 independent centroid, costs, fixed-target gauge verified")
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
