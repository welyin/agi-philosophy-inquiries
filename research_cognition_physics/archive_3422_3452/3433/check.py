"""Shared hinge, resolved normal-mode clocks, and the force of an equal-energy transfer."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def spectrum(length, gap, arms):
    return np.hypot(gap, arms/length)


def observations(length, gap, arms, pair, site, count):
    freq = spectrum(length,gap,arms)
    j,k = pair
    low, high = freq[j-1],freq[k-1]
    a,b = arms[j-1],arms[k-1]
    plus = high+low
    minus = (b*b-a*a)/(length**2*plus)
    contrast = gap**2/(low*high)
    positions = np.arange(1,count+1)
    shape = math.sqrt(2/(count+1))*np.sin(positions*math.pi*site/(count+1))
    quadratic_matrix_element_times_mass = abs(shape[j-1]*shape[k-1])/math.sqrt(low*high)
    differences = [freq[y]-freq[x] for x in range(count) for y in range(x+1,count)
                   if (x+1,y+1) != (j,k)]
    sums = [freq[y]+freq[x] for x in range(count) for y in range(x,count)
            if (x+1,y+1) != (j,k)]
    competitors = differences+sums+[0.]
    return {"plus": float(plus), "minus": float(minus),
            "force_plus": float(plus*(1-contrast)/length),
            "force_minus": float(minus*(1+contrast)/length),
            "pressure_exponent_plus_minus": [float(1-contrast),float(1+contrast)],
            "edge_quadratic_matrix_element_times_mass": float(quadratic_matrix_element_times_mass),
            "nearest_other_sum_or_difference": [
                float(min(min(abs(w-line) for w in competitors),abs(plus-minus))) for line in (plus,minus)]}


def level(arm, length, L0, gap, tracking):
    if tracking:
        e = math.hypot(gap*L0,arm)/length
        return e,e/length
    e = math.hypot(gap,arm/length)
    return e,arm**2/(e*length**3)


def equilibrium(photons, mode, arms, gap, g, L0, upper, stiffness, tracking):
    def energy_force(l):
        e,force = level(arms[mode-1],l,L0,gap,tracking)
        return photons*g/l+e,photons*g/l**2+force
    initial,initial_load = energy_force(L0)
    threshold = energy_force(upper)[1]/(upper-L0)
    row = {"cavity_number":photons,"matter_mode":mode,"stiffness":stiffness,"tracking":int(tracking),
           "required_stiffness_strict_lower_bound":threshold,"initial_energy":initial,
           "initial_outward_load":initial_load}
    if stiffness <= threshold:
        row["interior_equilibrium"] = 0
        return row
    lo, hi = L0,upper
    for _ in range(56):
        mid = (lo+hi)/2
        if energy_force(mid)[1] > stiffness*(mid-L0):
            lo = mid
        else:
            hi = mid
    l = (lo+hi)/2
    final, force = energy_force(l)
    spring = .5*stiffness*(l-L0)**2
    a = upper/math.sqrt(3)
    angle = 2*math.pi-6*math.asin(a/(2*math.sqrt(a*a-l*l/4)))
    row.update({"interior_equilibrium":1,"length":l,"angle_deficit":angle,"final_excitation_energy":final,
                "restoring_load":force,"spring_energy":spring,"recoverable_or_dissipated":initial-final-spring})
    return row


def run(cfg):
    base = json.loads((HERE/cfg["hinge_inputs"]).read_text(encoding="utf8"))
    old = json.loads((HERE/cfg["hinge_results"]).read_text(encoding="utf8"))["observations"]
    L0, a = old[0]["hinge_length"],base["outer_length"]
    g, kappa = base["quantum_energy_times_length"],base["spring_stiffness"]
    size = cfg["mechanical_sites"]
    pair = cfg["modes"]
    sites = np.arange(1,size+1)
    arms = g*np.sin(np.pi*sites/(2*(size+1)))/math.sin(np.pi/(2*(size+1)))
    j,k = pair
    lower_energy = ((arms[k-1]**2-arms[j-1]**2)/g-g)/(2*L0)
    gap = math.sqrt(lower_energy**2-(arms[j-1]/L0)**2)
    oscillator_mass = cfg["transverse_mass"]
    torsion = oscillator_mass*(g/(2*(size+1)*math.sin(math.pi/(2*(size+1)))))**2
    op = np.diag(2*np.ones(size))-np.diag(np.ones(size-1),1)-np.diag(np.ones(size-1),-1)
    rows = []
    obs0 = observations(L0,gap,arms,pair,cfg["drive_site"],size)
    assert math.isclose(obs0["minus"],g/L0,rel_tol=1.e-13)
    for d in old:
        l = d["hinge_length"]
        measured = observations(l,gap,arms,pair,cfg["drive_site"],size)
        eig = np.linalg.eigvalsh(gap*gap*np.eye(size)+torsion/oscillator_mass*((size+1)/l)**2*op)
        assert np.max(np.abs(np.sqrt(eig)-spectrum(l,gap,arms))) < 1.e-12
        for name in ("plus","minus"):
            measured[name+"_relative_to_original"] = measured[name]/obs0[name]
        optical = L0/l
        assert abs(measured["plus_relative_to_original"]*measured["minus_relative_to_original"]-optical**2)<1.e-12
        def same_length_ratio(variation, ratio):
            x = spectrum(L0,gap*variation,arms)
            y = spectrum(L0*ratio,gap*variation,arms)
            return ratio*(y[j-1]+y[k-1])/(x[j-1]+x[k-1])
        error = cfg["gap_and_spatial_gain_fractional_box"]
        ratio_min,ratio_max = d["cavity_line_relative_to_unloaded_interval"]
        smaller = same_length_ratio((1-error)/(1+error),1/ratio_max)
        larger = same_length_ratio((1+error)/(1-error),1/ratio_min)
        measured.update({"source_cavity_quanta":d["n"],"length":l,"cavity_ratio":optical,
                         "plus_over_cavity_interval":[smaller,larger],
                         "minus_over_cavity_interval":[1/larger,1/smaller]})
        rows.append(measured)
    beta = []
    for tracking in (False,True):
        for stiffness in (kappa,cfg["higher_stiffness"]):
            for photons,mode in ((1,j),(0,k)):
                beta.append(equilibrium(photons,mode,arms,gap,g,L0,math.sqrt(3)*a,stiffness,tracking))
    # Stronger support in the tracking apparatus admits both load sectors at the same length.
    assert abs(beta[-1]["length"]-beta[-2]["length"]) < 2.e-12
    return {"gap":gap,"arms":arms.tolist(),"torsional_spring":torsion,
            "fixed_onsite_spring":oscillator_mass*gap**2,
            "tracking_onsite_torsional_spring":oscillator_mass*(gap*L0/(size+1))**2,
            "spectroscopy":rows,"source_routing":beta}


def equal(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(equal(x[k],y[k]) for k in x)
    if isinstance(x,list):
        return len(x)==len(y) and all(equal(a,b) for a,b in zip(x,y))
    return math.isclose(x,y,rel_tol=3.e-9,abs_tol=1.e-12)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--check",action="store_true")
    data = run(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    target = HERE/"results.json"
    if args.parse_args().check:
        assert equal(data,json.loads(target.read_text(encoding="utf8")))
        print("3433 two local transitions, full spring spectrum, source loads and uncertainty verified")
    else:
        target.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
