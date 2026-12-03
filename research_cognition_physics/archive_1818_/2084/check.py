"""Reciprocal shell work, an independent exterior clock and endpoint-blind compensation."""
import argparse
from decimal import Decimal, getcontext
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
getcontext().prec = 80
D = Decimal


def read(path):
    return json.loads((HERE/path).read_bytes(), parse_float=D)


def mixed(values):
    return values[0]-values[1]-values[2]+values[3]


def num(x):
    return float(f"{x:.11g}")


def synthetic(data):
    r1, r2 = map(D, data["radii"])
    k = D(data["spring_constant"])
    dl, dh = ([D(v) for v in data[tag]] for tag in ["lower_rest_displacements", "upper_rest_displacements"])
    # Unknown local and joint offsets are intentionally retained.
    el, eh = [D(v) for v in ["1","2","3","5"]], [D(v) for v in ["7","8","11","14"]]
    def energy(r, rest, disp):
        return [e+k*(r-d)**2/2 for e,d in zip(rest,disp)]
    def outward(disp):
        return [k*(r2-r1)*((r1+r2)/2-d) for d in disp]
    gaps = []
    for r in [r1, r2]:
        gaps.append([h-l for l,h in zip(energy(r,el,dl), energy(r,eh,dh))])
    low, high = outward(dl), outward(dh)
    transfer = mixed(gaps[1])-mixed(gaps[0])
    eighth = mixed(high)-transfer-low[0]+low[1]+low[2]
    assert eighth == low[3] and mixed(high)-mixed(low)==transfer
    leak = D(data["one_missing_battery_payment"])
    return {"mixed_gap_change":num(transfer), "eighth_radial_work_from_seven_and_two_gap_tables":num(eighth),
            "eighth_direct":num(low[3]), "eight_work_residual_after_unreported_assist":num(-leak)}


def calculate():
    cfg=read("inputs.json")
    geometry=read(cfg["two_layer_receiver"])
    old=read(cfg["prior_radial_prediction"])
    units=read(cfg["cart_units_and_SI"])["SI_example"]
    cart=read(cfg["cart_mixed_spectra"])
    optics=read(cfg["optical_reference"])
    grav=D(geometry["G_SI"])
    shell=D(geometry["receiver_kg"])
    c=D(units["c_m_per_s"])
    planck=D(units["h_J_s"])
    gap=D(units["gap_eV"])*D(units["J_per_eV"])
    layers=[(D(a),D(w)) for a,w in geometry["homothetic_layers"]]
    r1,r2=map(D,geometry["radii_m"])
    thickness=sum(w/a for a,w in layers)
    assert sum(w for _,w in layers)==1 and D(geometry["inside_radius_m"])<min(a*r1 for a,_ in layers)
    binding=[D(cart["binding_over_g"][key])*gap for key in ["00","01","10","11"]]
    bind=mixed(binding)
    assert abs(bind/gap+D(optics["four_stop_dark_to_ground_gap_mixed_difference"]))<D("1e-9")
    d=lapse_change=grav*shell*thickness*(1/r1-1/r2)/(c*c)
    common=grav*shell*thickness*(1/r1-1/r2)
    work=bind*d
    seat=D(cart["empty_and_extra_seat_mixed"][1])*gap*d
    assert abs((work-D(old["external_expansion_work_binding_J"]))/work)<D("1e-9")
    # An exterior clock remains at a fixed site. Keep 80 decimal digits for the common-frequency cancellation.
    rext=D(2)
    def center_to_clock_factor(r):
        return 1+grav*shell*(1/rext-thickness/r)/(c*c)
    optical_gaps=[-gap/2-e for e in binding]
    freq=[[g*center_to_clock_factor(r)/planck for g in optical_gaps] for r in [r1,r2]]
    line_shift=mixed(freq[1])-mixed(freq[0])
    assert abs(line_shift+work/planck)<D("1e-59")
    ul, uh=map(D,cfg["annulus_witness_bounds_m"])
    assert max(a*r1 for a,_ in layers)<ul<uh<min(a*r2 for a,_ in layers)
    moved=D(cfg["positive_bypass_mass_kg"])
    def paired_potential(r):
        return grav*shell*moved*sum(w*(1/max(a*r,ul)-1/max(a*r,uh)) for a,w in layers)
    def paired_radial_gradient(r):
        return grav*shell*moved*sum(w*(int(a*r>uh)-int(a*r>ul))/(a*r*r) for a,w in layers)
    annular=paired_potential(r2)-paired_potential(r1)
    assert paired_radial_gradient(r1)==paired_radial_gradient(r2)==0
    breakpoints=sorted({r1,r2}|{b/a for a,_ in layers for b in [ul,uh]})
    integral=D(0)
    for lo,hi in zip(breakpoints,breakpoints[1:]):
        mid=(lo+hi)/2
        integral+=paired_radial_gradient(mid)*mid**2*(1/lo-1/hi)
    assert abs(integral-annular)<D("1e-95")
    ratio=abs(annular/work)
    return {"no_gravity_reversible_and_directed_examples":synthetic(cfg["synthetic_passive_spring_in_independent_units"]),
            "two_layer_shape_factor":num(thickness), "external_reference_radius_example_m":num(rext),
            "shell_lapse_change_first_order":num(lapse_change),
            "binding_only_expansion_work_J":num(work), "loaded_extra_spring_contribution_J":num(seat),
            "whole_loaded_minus_empty_mixed_work_J":num(work+seat),
            "upper_dark_minus_lower_binding_signed_external_frequency_shift_Hz":num(line_shift),
            "characteristic_one_radian_time_s_if_interrogating_this_mixed_frequency":num(1/(D("6.2831853071795864769")*abs(line_shift))),
            "equivalent_binding_mass_from_radial_work_kg":num(work/common),
            "other_apparatus_fractional_uncertainty_over_single_clock_fractional_shift":
                num(D(cfg["clock_comparison_fractional_uncertainty_from_other_apparatus"])/abs(d)),
            "annular_exchange_mass_kg":num(moved), "annular_endpoint_force_change_N":[0,0],
            "annular_full_work_J":num(annular), "annular_work_over_binding_magnitude":num(ratio),
            "max_annular_positive_mass_for_half_signal_kg":num(moved/(2*ratio))}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    raw=(json.dumps(calculate(),indent=2)+"\n").encode("utf-8")
    dest=HERE/"results.json"
    if args.check:
        if dest.read_bytes()!=raw:
            raise SystemExit("shell/work results differ")
    else:
        dest.write_bytes(raw)
    print("2084 reciprocal shell work",hashlib.sha256(raw).hexdigest()[:12])
