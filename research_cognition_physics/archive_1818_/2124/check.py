"""Single integer dipole: thermal smoothing on a cubic network and finite-stock errors."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def log_theta_upper(a):
    # Sum exp(-a k^2) <= 1 + 2 exp(-a)/(1-exp(-3a)) for positive a.
    return math.log1p(2*math.exp(-a)/(-math.expm1(-3*a)))


def finite_cubic_green(side):
    # Fourier transform averaged over transverse planes: no infinite-box extrapolation.
    z = 4*np.sin(math.pi*np.arange(side)/side)**2
    transverse = z[:,None]+z[None,:]
    profile = np.empty(side)
    for i,term in enumerate(z):
        spectrum = transverse+term
        inv = np.zeros_like(spectrum)
        np.divide(1,spectrum,out=inv,where=spectrum>0)
        profile[i] = inv.mean()
    return np.fft.ifft(profile).real


def cubic_bounds(side, temperature, cutoff, separations):
    edges = 3*side**3
    dual_scale = 2*math.pi**2*temperature
    delta = math.expm1(edges*log_theta_upper(dual_scale/12)+3*log_theta_upper(dual_scale*side))
    assert delta < 1
    log_ratio = math.log1p(delta)-math.log1p(-delta)
    shift_max = math.sqrt(max(separations)+1)
    tail = 2*edges*math.exp(log_ratio-(cutoff-shift_max)**2/(2*temperature))
    assert cutoff > shift_max and tail < 1
    error = temperature*(log_ratio-math.log1p(-tail))
    green = finite_cubic_green(side)
    values = []
    for r in separations:
        diff = float(green[r]-green[r+1])
        reference = 1/(4*math.pi*r*(r+1))
        amin, amax = diff-error, diff+error
        assert amin > 0
        # Resolve the sign with a bistable equal-degeneracy probe on independent equilibrated trials.
        contrast_min = 0.5*math.tanh(amin/(2*temperature))
        shot_count = math.ceil(math.log(40)/(2*(contrast_min/2)**2))
        values.append(dict(r=r,free_step_over_continuum_lower=math.floor(amin/reference*1e6)/1e6,
                           free_step_over_continuum_upper=math.ceil(amax/reference*1e6)/1e6,
                           lower_abs_bias_from_one_half=round(contrast_min,10),
                           sufficient_independent_samples_95pct=shot_count))
    return dict(edge_count=edges,cycle_rank=edges-side**3+1,dual_tail_upper=float(f"{delta:.8g}"),
                overflow_probability_upper=float(f"{tail:.8g}"),
                absolute_step_error_over_stiffness=float(f"{error:.8g}"),
                max_field_energy_at_cutoff=edges*cutoff**2/2,
                per_edge_level_count=2*cutoff+1,window=values)


def small_graph_test():
    # Tree is the star 0->1,2,3. Chords are 1->2,2->3,3->1.
    cycles = np.array([[1,0,-1],[-1,1,0],[0,-1,1],[1,0,0],[0,1,0],[0,0,1]])
    path = np.array([1,0,0,0,0,0])
    gram = cycles.T@cycles
    shift = np.linalg.solve(gram,cycles.T@path)
    projection = path-cycles@shift
    e_star = float(projection@projection)/2
    assert np.allclose(cycles.T@projection,0)
    result = []
    modes = np.array(list(itertools.product(range(-14,15),repeat=3)))
    divergence_free = modes@cycles.T
    e0 = np.sum(divergence_free**2,axis=1)/2
    e1 = np.sum((divergence_free+path)**2,axis=1)/2
    dual_sq = np.sum((modes@np.linalg.inv(gram))*modes,axis=1)
    phases = np.cos(2*math.pi*(modes@shift))
    for t in (.15,.5,1.5,4.):
        unshifted = np.exp(-e0/t)
        shifted = np.exp(-e1/t)
        free = -t*math.log(shifted.sum()/unshifted.sum())
        dual = np.exp(-2*math.pi**2*t*dual_sq)
        from_dual = e_star-t*math.log(float(dual@phases)/float(dual.sum()))
        assert abs(free-from_dual)<2e-9
        assert free >= e_star-1e-12
        du = float(shifted@e1/shifted.sum()-unshifted@e0/unshifted.sum())
        result.append(dict(T=t,free_work=round(free,9),thermal_internal_energy_change=round(du,9),
                           reversible_heat_to_field=round(du-free,9)+0.0))
    return dict(continuous_single_pair=e_star,zero_temperature_single_pair=float(e1.min()),
                temperature_scan=result)


def run():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    old = json.loads((HERE/cfg["transfer_record"]).read_bytes())
    assert old["exact_cases"][0]["exact"][0]["work"] == 0.5
    return {"cube":cubic_bounds(cfg["side"],cfg["k_B_T_over_link_stiffness"],
                cfg["finite_edge_limit"],cfg["distances_one_step_along_axis"]),
            "small_graph":small_graph_test()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    dest = HERE/"results.json"
    raw = (json.dumps(run(),indent=2)+"\n").encode()
    if cli.parse_args().check:
        if dest.read_bytes()!=raw:
            raise ValueError("single-dipole thermal benchmark changed")
    else:
        dest.write_bytes(raw)
    print("2124 one dipole thermal integer links",hashlib.sha256(raw).hexdigest()[:12])
