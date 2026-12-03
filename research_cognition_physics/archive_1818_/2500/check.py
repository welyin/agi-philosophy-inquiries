"""Two optical impulses on the same timelike sheets; an unresolved rapidity test."""
import argparse
import hashlib
import json
from math import acosh, asinh, cosh, exp, fsum, isclose, sinh, sqrt
from pathlib import Path


HERE=Path(__file__).resolve().parent


def impulses(energy,area,rapidity,width):
    # Inputs are local coordinates in the common observer's orthonormal basis,
    # signature (-,+). Output is the integrated corrected impulse divided by kappa.
    result=[]
    for k_z in (1,-1):
        omega=cosh(rapidity)-k_z*sinh(rapidity)
        normal_dot_k=-sinh(rapidity)+k_z*cosh(rapidity)
        xmax=width/abs(normal_dot_k)
        steps=64
        d_lambda=2*xmax/steps
        def source(lam):
            proper_distance=lam*normal_dot_k
            profile=max(0,1-abs(proper_distance)/width)/width
            return energy/area * omega**2 * profile
        integral=d_lambda*fsum(source(-xmax+(j+.5)*d_lambda) for j in range(steps))
        assert isclose(integral,energy/area*omega,rel_tol=2e-14)
        result.append(integral)
    return result


def unresolved(masses,rapidities):
    return [fsum(m*exp(s*r) for m,r in zip(masses,rapidities)) for s in (-1,1)]


def evaluate():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    source=json.loads((HERE/cfg["receipt_heat_results"]).read_text(encoding="utf-8"))
    mu=cfg["ground_rest_energy_over_heat_gap"]
    rapidities=cfg["example_normal_rapidities"]
    areas=cfg["example_areas"]
    rows=[]
    for cold_i in (0,1):
        for cold_f in (0,1):
            energies=(mu+cold_f,mu+1-cold_i)
            trace=[impulses(m,a,x,cfg["proper_thickness"]) for m,a,x in zip(energies,areas,rapidities)]
            resolved=fsum(a*sqrt(v[0]*v[1]) for a,v in zip(areas,trace))
            combined=[fsum(area*t[j] for area,t in zip(areas,trace)) for j in (0,1)]
            ambiguous=sqrt(combined[0]*combined[1])
            bound=cosh(abs(rapidities[0]-rapidities[1])/2)
            assert isclose(resolved,2*mu+1+cold_f-cold_i,rel_tol=2e-14)
            assert resolved <= ambiguous <= resolved*bound + 1e-12
            rows.append({"initial_final_C":[cold_i,cold_f],"two_pixels_I_over_kappa":trace,
                         "resolved_rest":resolved,"coarse_geometric_mean":ambiguous,
                         "recovered_Q":round(resolved-2*mu-1)})
    rho=acosh((2*mu+1)/(2*mu))
    low=unresolved((mu,mu),(rho,-rho))
    high=unresolved((mu,mu+1),(0,0))
    assert all(isclose(a,b) for a,b in zip(low,high))
    momentum=mu*sinh(rho)
    assert isclose(2*(sqrt(mu**2+momentum**2)-mu),1)
    predictions={}
    for name,row in source["rows"].items():
        distribution=row["joint_tide_heat_minus_zero_plus"]
        marg=[fsum(v[i] for v in distribution.values()) for i in range(3)]
        inferred=marg[2]-marg[0]
        assert abs(inferred-row["moments"]["heat"])<2e-10
        predictions[name]={"resolved_rest_over_gap":2*mu+1+inferred,"predicted_Q_over_gap":inferred,
                           "three_rest_energy_probabilities":marg}
    difference=predictions["joint_at_0"]["predicted_Q_over_gap"]-predictions["joint_fully_logged"]["predicted_Q_over_gap"]
    assert abs(difference-source["same_window_coarse_minus_fine"]["heat_over_gap"])<2e-10
    actual_limits=[]
    for m1,m2 in ((mu,mu),(mu,mu+1)):
        low_mass=m1+m2
        next_mass=low_mass+1
        dmax=2*asinh(sqrt((next_mass**2-low_mass**2)/(4*m1*m2)))
        test=unresolved((m1,m2),(0.,dmax))
        assert isclose(sqrt(test[0]*test[1]),next_mass)
        actual_limits.append(dmax)
    return {"round":2500,"units":"heat gap = 1; all impulses divided by kappa",
            "resolved_trials":rows,"undistinguishable_unresolved_pair":{
                "Q_choices":[-1,0],"opposite_rapidities_absolute_value":rho,
                "opposite_momenta":momentum,"external_kinetic_payment":1,
                "low_rest_measurements":low,"high_rest_measurements":high},
            "sufficient_arbitrary_mass_allocation_spread_cutoff":2*acosh((2*mu+2)/(2*mu+1)),
            "actual_two_carrier_adjacent_class_spread_limits":actual_limits,
            "sharp_actual_class_spread_cutoff":min(actual_limits),
            "prepared_rapidity_spread_bound_factor":cosh(abs(rapidities[0]-rapidities[1])/2),
            "expected_from_2497":predictions,"same_window_mean_heat_difference":difference,
            "fractional_difference_to_initial_mass":abs(difference)/(2*mu+1)}


def normalize(obj):
    if isinstance(obj,float): return float(format(obj,".10g"))
    if isinstance(obj,list): return [normalize(x) for x in obj]
    if isinstance(obj,dict): return {k:normalize(v) for k,v in obj.items()}
    return obj


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=(json.dumps(normalize(evaluate()),indent=2,sort_keys=True)+"\n").encode()
    file=HERE/"results.json"
    if args.check:
        if file.read_bytes()!=result: raise SystemExit("2500 output mismatch")
    else:
        file.write_bytes(result)
    print("2500",hashlib.sha256(result).hexdigest()[:12])


if __name__=="__main__": main()
