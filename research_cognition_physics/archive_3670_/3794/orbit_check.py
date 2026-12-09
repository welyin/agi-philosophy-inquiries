"""Secular energy and torque closure for three Galilean moons."""
from pathlib import Path
import argparse
import json
import math
HERE=Path(__file__).resolve().parent


def compute(d):
    mu=d["jupiter_GM_km3_s2"]*1e9
    year=d["year_s"]
    a=[x*1000 for x in d["semimajor_km"]]
    mass=[x*1e9/d["G_SI"] for x in d["satellite_GM_km3_s2"]]
    n=[math.sqrt(mu/x**3) for x in a]
    L=[m*math.sqrt(mu*r) for m,r in zip(mass,a)]
    x=[-2/3*y*1e-10/year for y in d["secular_ndot_over_n_1e10_yr"]]
    dx=[2/3*y*1e-10/year for y in d["formal_halfwidth"]]
    weights=[(n[0]-v)*l/2 for v,l in zip(n,L)]
    power=sum(v*y for v,y in zip(weights,x))
    error=sum(abs(v)*y for v,y in zip(weights,dx))
    torque=sum(l*y/2 for l,y in zip(L,x))
    dE=sum(freq*l*y/2 for freq,l,y in zip(n,L,x))
    assert math.isclose(power,n[0]*torque-dE,rel_tol=1e-12)
    normalized_power=d["reference_heat_TW"]*1e12
    same=normalized_power/sum(weights)
    e0=d["mean_eccentricity"][0]
    free=mu*mass[0]/(2*a[0])*e0**2/(1-e0**2)
    alternative=power-d["alternative_outer_torque_fraction_of_net"]*torque*(n[0]-n[2])
    # Eccentricity growth term in n1 Ldot - Edot for fixed a-dot.
    de=[d["eccentricity_drift_cost_TW"]*1e12*year/(n[0]*l*e/math.sqrt(1-e**2))
        for l,e in zip(L,d["mean_eccentricity"])]
    return {"fitted_semimajor_drift_cm_per_year":[u*r*year*100 for u,r in zip(x,a)],
            "migration_power_parts_TW":[w*y*1e-12 for w,y in zip(weights,x)],
            "inferred_circular_missing_mechanical_power_TW":power*1e-12,
            "formal_componentwise_box_TW":[(power-error)*1e-12,(power+error)*1e-12],
            "input_orbital_power_from_inner_torque_TW":n[0]*torque*1e-12,
            "mechanical_orbital_energy_gain_TW":dE*1e-12,
            "net_torque_Nm":torque,
            "outer_torque_alternative_TW":alternative*1e-12,
            "common_migration_at_reference_heat_cm_per_year":[same*r*year*100 for r in a],
            "isolated_free_circularization_energy_J":free,
            "time_at_reference_heat_yr":free/normalized_power/year,
            "abs_single_edot_per_year_for_declared_power":[float(v) for v in de]}


def agrees(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(agrees(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(agrees(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-20)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    d=json.loads((HERE/"orbit_inputs.json").read_text(encoding="utf8"))
    out=compute(d)
    path=HERE/"orbit_results.json"
    if ap.parse_args().check:
        assert agrees(out,json.loads(path.read_text(encoding="utf8")))
        print("3794 orbital source, counter-torques and finite eccentricity ledger reproduced")
    else:
        path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
