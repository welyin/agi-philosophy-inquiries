"""Separate a compact transverse source from regular free shear on a finite ring."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def particular(z, weights, centers):
    return -sum(w/(z-c)**2 for w,c in zip(weights,centers))


def simulate(cfg, energy, phase):
    n, r, d = cfg["stations"], cfg["station_radius"], cfg["core_offset"]
    angles = 2*np.pi*np.arange(n)/n
    coords = r*np.exp(1j*angles)
    centers = [d,-d]
    w = np.array(energy)*cfg["weight_per_calibrated_energy"]
    target = complex(*cfg["target"])
    coeff = np.zeros(30,complex)
    coeff[[0,1,3,24,27]] = np.exp(1j*phase)*np.array([.037+.018j,-.024j,.032,.041j,-.039])
    assert sum(abs(coeff)) <= cfg["free_shear_bound"]
    def field(z):
        return particular(z,w,centers) + np.polynomial.polynomial.polyval(z,coeff)
    readings = field(coords) + cfg["station_shear_error"]*np.exp(1j*(phase+3*angles))
    true_area = 1-abs(field(target))**2
    return coords,readings,w,true_area


def estimates(coords, readings, cfg):
    d = cfg["core_offset"]
    moments = np.array([(coords**(j+2)*readings).mean() for j in (0,1)])
    w = np.array([(-moments[0].real-moments[1].real/(2*d))/2,
                  (-moments[0].real+moments[1].real/(2*d))/2])
    return moments,w


def moment_bounds(cfg):
    r,d,n = cfg["station_radius"],cfg["core_offset"],cfg["stations"]
    eta,B,U = cfg["station_shear_error"],cfg["free_shear_bound"],cfg["geometry_weight_budget"]
    rho = (d/r)**n
    return np.array([r**(j+2)*eta + B*r**n/(1-r**n) +
                     U*d**j*((j+1)*rho/(1-rho)+n*rho/(1-rho)**2)
                     for j in (0,1)])


def compute(cfg):
    n,r,d = cfg["stations"],cfg["station_radius"],cfg["core_offset"]
    B,eta = cfg["free_shear_bound"],cfg["station_shear_error"]
    centers = np.array([d,-d])
    baseline = np.array(cfg["calibration_energy"])
    other = np.array(cfg["holdout_energy"])
    assert all(baseline>0) and max(sum(baseline),sum(other))*cfg["weight_per_calibrated_energy"] <= cfg["geometry_weight_budget"]
    bounds = moment_bounds(cfg)
    coords,data,w,_ = simulate(cfg,baseline,0.2)
    moments,calibrated = estimates(coords,data,cfg)
    weight_error = (bounds[0]+bounds[1]/(2*d))/2
    assert np.all(abs(calibrated-w) <= weight_error)
    assert np.all(abs(moments.imag) <= bounds)
    z,obs,w1,true_area = simulate(cfg,other,1.91)
    target = complex(*cfg["target"])
    assert all(abs(target-centers)>cfg["core_radius"]) and r>d+cfg["core_radius"]
    projected = calibrated*other/baseline
    projected_errors = weight_error*other/baseline
    test_moments,_ = estimates(z,obs,cfg)
    pred_moments = np.array([-sum(projected), -2*(projected@centers)])
    holdout_bounds = bounds + [sum(projected_errors),2*d*sum(projected_errors)]
    assert np.all(abs(test_moments-pred_moments) <= holdout_bounds)
    residual = obs - particular(z,projected,centers)
    # Evaluate only the regular component using the sampled analytic series.
    reconstruction = np.polynomial.polynomial.polyval(target/r,np.fft.fft(residual)/n)
    total = reconstruction + particular(target,projected,centers)
    s = abs(target)
    geom = lambda x: (1-x**n)/(1-x)
    ring_error = eta + sum(projected_errors)/(r-d)**2
    shear_error = (sum(projected_errors/abs(target-centers)**2)
                   + ring_error*geom(s/r)
                   + B*(r**n*geom(s)/(1-r**n) + s**n/(1-s)))
    initial_area = 1-abs(total)**2
    area_error = shear_error*(2*abs(total)+shear_error)
    assert abs(total)+shear_error<1 and abs(true_area-initial_area)<area_error
    hidden = []
    source_center = particular(0j,w,centers)
    for k in cfg["blind_example_station_counts"]:
        ring = r*np.exp(2j*np.pi*np.arange(k)/k)
        def invisible(x):
            return B*(x**k-r**k)/(1-r**k*x**k)
        assert max(abs(invisible(ring))) < 1e-12
        area = [1-abs(source_center+sign*invisible(0j))**2 for sign in (-1,1)]
        gap = abs(area[0]-area[1])
        assert abs(gap-4*abs(source_center)*B*r**k)<1e-12
        hidden.append({"stations":k,"areas":np.round(area,12).tolist(),"gap":round(gap,12)})
    return {"round":2460,"calibrated_weights":calibrated.round(12).tolist(),
            "max_error_per_calibrated_weight":round(weight_error,12),
            "predicted_holdout_moments":pred_moments.round(12).tolist(),
            "moment_error_limits":holdout_bounds.round(12).tolist(),
            "holdout_area_prediction":round(initial_area,12),
            "independently_evaluated_model_area":round(true_area,12),
            "holdout_area_error_limit":round(area_error,12),"finite_station_counterexamples":hidden}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    replay = parser.parse_args().check
    result = compute(json.loads((HERE/"inputs.json").read_bytes()))
    output = HERE/"results.json"
    if output.exists() or replay:
        assert result == json.loads(output.read_bytes())
    else:
        output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("2460 primary",hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
