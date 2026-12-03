"""Invert independently specified entropy and boost-weighted matter source in homogeneous cells."""
import argparse
import hashlib
import json
from math import hypot, pi
from pathlib import Path

HERE=Path(__file__).resolve().parent


def matched_states(first,second):
    t,s,sm,sp,*_=first
    hot,z,zm,zp,*_=second
    q=s*t**3/(z*hot**3)
    velocity=(1-q*q)/(1+q*q)
    before=s*t**3
    after=z*hot**3*q
    assert abs(before-after)<2e-14*before
    stress_ratio=(hot/t)*q
    enclosure=[((s-sm)/(z+zp))*(t/hot)**2,((s+sp)/(z-zm))*(t/hot)**2]
    assert enclosure[0]<=stress_ratio<=enclosure[1]
    # Cross-check with a contraction of the tabulated perfect-fluid stress in lab coordinates.
    gamma=(1-velocity*velocity)**-0.5
    enthalpy=z*hot**4
    t00_plus_tzz_minus_2t0z=enthalpy*gamma**2*(1-velocity)**2
    assert abs(t00_plus_tzz_minus_2t0z/(s*t**4)-stress_ratio)<1e-12
    return {"temperatures_MeV":[t,hot],"target_hot_doppler":round(q,9),"target_hot_beta":round(velocity,9),
            "boost_weighted_source_ratio_hot_over_cold":round(stress_ratio,9),
            "ratio_range_if_entropy_rectangles_retuning_q":[round(x,9) for x in enclosure]}


def calculate():
    data=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    rows={row[0]:row for row in data["HotQCD_rows"]}
    cases=[matched_states(rows[t1],rows[t2]) for t1,t2 in data["matched_entropy_trials_MeV"]]
    cms=data["CMS"]
    c=cms["c_s_squared"]
    spread=hypot(cms["stat"],cms["syst"])
    formula=lambda x:2/(1+x)
    estimates=[{"temperature":t,"boost_vs_thermal_tangent_ratio":round(formula(row[4]),8),
                "range_from_printed_speed_errors":[round(formula(row[4]+row[6]),8),round(formula(row[4]-row[5]),8)]}
               for t,row in rows.items()]
    # Energy e and entropy s obey e+p=T*s; this invariant is independent of material velocity.
    invariant={t:pi/(row[1]*t**2) for t,row in rows.items()}
    assert all(invariant[x]>invariant[y] for x,y in zip(sorted(rows),sorted(rows)[1:]))
    t1,t2=200,220
    # Conservative paired uncertainty from separate fractional bounds on S and B.
    epsilon_f=0.02
    errors=[(1-epsilon_f)/(1+epsilon_f)**2,(1+epsilon_f)/(1-epsilon_f)**2]
    separated=invariant[t2]*errors[1]<invariant[t1]*errors[0]
    assert separated
    a,b=0.6,1.4
    # Independent exact conformal finite difference counterexample: s=A*T^3.
    t=2.
    source=lambda v,T: T**4*v**2
    entropy=lambda v,T: T**3*v
    other=t*(b/a)**(1/3)
    assert abs(entropy(a,other)-entropy(b,t))<1e-12
    assert abs(source(a,other)-source(b,t))>1
    return {"equal_entropy_current_pairs":cases,"table_tangent_ratios":estimates,
            "cms_conditional_tangent_ratio":round(formula(c),8),
            "cms_propagated_stat_syst_quadrature_interval":[round(formula(c+spread),8),round(formula(c-spread),8)],
            "invariant_at_200_and_220_MeV_inverse_MeV2":[invariant[t1],invariant[t2]],
            "two_percent_rectangles_separate_200_and_220_at_central_eos":separated,
            "log_temperature_condition_numbers_for_invariant":{t:round(row[4]/(1-row[4]),8) for t,row in rows.items()}}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    check=cli.parse_args().check
    raw=(json.dumps(calculate(),indent=2)+"\n").encode()
    path=HERE/"results.json"
    if check or path.exists():
        if path.read_bytes()!=raw:
            raise ValueError("Thermal and moving source check changed")
    else:
        with path.open("xb") as out:
            out.write(raw)
    print("2414 main",hashlib.sha256(raw).hexdigest()[:12])
