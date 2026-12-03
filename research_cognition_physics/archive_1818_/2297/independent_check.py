"""Test visible electric/magnetic stress by a finite signed charge and straight-through arc."""
import argparse
from hashlib import sha256
import json
from math import erf, exp, pi, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent


def tidy(x):
    out=round(float(x),12)
    return out if out else 0.


def contrast(electric, magnetic, speed, length):
    """Both charge signs and both directions use the same surveyed great-circle arc."""
    duration=length/speed
    outputs={}
    for direction in (-1,1):
        # Unknown sign-even loads can depend on traversal direction and speed.
        backgrounds=(.042+direction*.013, -.035+speed*.04-direction*.012)
        for charge in (-1,1):
            outputs[charge,direction]=(backgrounds[0]+charge*electric*duration,
                                      backgrounds[1]+charge*direction*magnetic*length)
    field_e=sum(s*outputs[s,v][0] for s,v in outputs)/(4*duration)
    field_b=sum(s*v*outputs[s,v][1] for s,v in outputs)/(4*length)
    assert abs(field_e-electric)<1e-14 and abs(field_b-magnetic)<1e-14
    return duration, field_e, field_b, outputs


def check():
    # Only the optical budget is imported as an independent comparator.
    geo=json.loads((HERE/"results.json").read_bytes())
    spec=json.loads((HERE/"inputs.json").read_bytes())
    k_lo,k_hi=geo["field_budget_interval"]
    k=(spec["a_sphere"]**-2+spec["b_time_factor"]**-2)/2
    e=.3
    b_full=sqrt(k-e*e)
    b_partial=.2
    length=.2
    err=.001
    vis={}
    for label,b in [("visible_full",b_full),("visible_partial",b_partial)]:
        rows=[]
        for speed in [.2,.4]:
            duration,field_e,field_b,out=contrast(e,b,speed,length)
            rows.append({"speed_over_c":speed,"duration":tidy(duration),
                         "centered_radial_electric_impulse":tidy(field_e*duration),
                         "centered_transverse_magnetic_impulse":tidy(field_b*length)})
        t0=length/.2
        # Each complete signed raw impulse mean is calibrated to absolute error <= err.
        de,db=err/t0,err/length
        sq=[(e-de)**2+(b-db)**2,(e+de)**2+(b+db)**2]
        remainder=[max(0,k_lo-sq[1]),k_hi-sq[0]]
        assert remainder[1]>=0
        vis[label]={"speed_holdout":rows,"visible_squared_interval":[tidy(x) for x in sq],
                    "positive_unseen_squared_interval_conditional":[tidy(x) for x in remainder]}
    spacing=length*(b_full-b_partial)
    width=.02
    single_correct=(1+erf(spacing/(2*sqrt(2)*width)))/2
    repeats=65
    limit=exp(-2*repeats*(single_correct-.5)**2)
    # A transparent phase-only magnetic-flux loop has a real finite alias.
    # Compare two cap areas; their first loop phases coincide by construction.
    area=.1
    phase_per_field_area=20.
    offset=2*pi/(phase_per_field_area*area)
    first=phase_per_field_area*(offset*area)
    second=phase_per_field_area*(offset*area/2)
    assert abs(first-2*pi)<1e-14 and abs(second-pi)<1e-14

    # SI example is a separate scale, not the geometric synthetic example or data.
    c=299792458.
    G=6.67430e-11
    eps0=8.8541878188e-12
    q_si=1.602176634e-19
    E_si,B_si=100.,1e-6
    arc,velocity=.01,1e5
    duration=arc/velocity
    visible_curvature=4*pi*G*eps0*(E_si**2+(c*B_si)**2)/c**4
    return {"round":2297,"arc_in_units_of_length_standard":length,
            "normalized_impulse_error_per_signed_mean":err,
            "two_visible_candidates":vis,
            "magnetic_pair_sum_on_opposite_tracks_full_vs_partial":
                [tidy(2*b*length) for b in (b_full,b_partial)],
            "normalized_single_signal_separation":tidy(spacing),
            "gaussian_pointer_width_in_same_units":width,
            "one_shot_correct_for_two_specified_calibrated_signals":tidy(single_correct),
            "independent_shots_for_example":repeats,"majority_error_upper":tidy(limit),
            "example_flux_loop_phase_changes_in_radians":[tidy(first),tidy(second)],
            "separate_SI_example":{"signed_radial_impulse_kg_m_per_s":q_si*E_si*duration,
                           "signed_transverse_impulse_kg_m_per_s":q_si*B_si*arc,
                           "field_energy_contribution_to_curvature_per_m2":visible_curvature},
            "physical_scope":"test-charge and known electromagnetic unit, real signed mechanical readout, registered ends and source/rail reactions; common field orientation; conditional Einstein-Maxwell budget"}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    opts=parser.parse_args()
    data=(json.dumps(check(),indent=2)+"\n").encode()
    path=HERE/"independent_results.json"
    if opts.check:
        if path.read_bytes()!=data: raise SystemExit("Changed visible transverse impulse or source bound.")
    else:
        path.write_bytes(data)
    print("2297 independent",sha256(data).hexdigest()[:12])
