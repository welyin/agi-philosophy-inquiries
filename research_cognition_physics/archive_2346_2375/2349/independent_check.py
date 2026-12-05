"""Recover two endpoint masses from calibrated finite-window calorimetry at two radii."""
import argparse
from decimal import Decimal as D, localcontext
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path


HERE=Path(__file__).resolve().parent


def root_f(m,r):
    return (1-2*m/r).sqrt()


def local_energy(before,after,r):
    return 2*(before-after)/(root_f(after,r)+root_f(before,r))


def infer(r1,e1,r2,e2):
    if not (0<r1<r2 and e1>0 and e2>0):
        raise ValueError("two distinct positive radii and nonzero local calorimetry required")
    denominator=r2/e2**2-r1/e1**2
    if not denominator:
        raise ValueError("singular readout")
    squared=(r2-r1+e1**2/(4*r1)-e2**2/(4*r2))/denominator
    if squared<=0:
        raise ValueError("positive outgoing mass loss impossible")
    loss=squared.sqrt()
    midpoint=r1*(1-squared/e1**2)/2-e1**2/(8*r1)
    before,after=midpoint+loss/2,midpoint-loss/2
    if not (0<=after<before<r1/2 and all(loss/e-e/(2*r)>0 for r,e in ((r1,e1),(r2,e2)))):
        raise ValueError("no outside-horizon nonnegative-mass branch")
    return before,after


def printed(x):
    return format(x,".15g")


def calculate():
    legacy=json.loads((HERE.parent/"../archive_1855_1892/1860"/"results.json").read_text(encoding="utf8"),parse_float=D)
    error=json.loads((HERE.parent/"../archive_1855_1892/1860"/"inputs.json").read_text(encoding="utf8"),parse_float=D)["calorimeter_absolute_error_length"]
    pay=legacy["active_payment"]
    r1,r2,r3=map(D,(10,30,15))
    e1,e2=pay["inner_local"],pay["outer_local"]
    before,after=infer(r1,e1,r2,e2)
    loss=before-after
    third=local_energy(before,after,r3)
    assert abs(loss-pay["annulus_mass"])<D("1e-14")
    assert abs(third-pay["middle_local"])<D("1e-14")
    alternatives=[]
    for mid in map(D,("0.04","0.20")):
        alt_loss=e1*(1-2*mid/r1-e1**2/(4*r1**2)).sqrt()
        start,end=mid+alt_loss/2,mid-alt_loss/2
        predicted=local_energy(start,end,r2)
        assert abs(local_energy(start,end,r1)-e1)<D("1e-65") and abs(predicted-e2)<error
        alternatives.append({"midpoint":printed(mid),"mass_loss":printed(alt_loss),
                             "outer_calorimeter":printed(predicted),"outer_residual":printed(predicted-e2)})
    # Same total null stress, two distinguishable source species with equal initial/final budgets.
    # Density 6t(1-t); A's increasing share 1/4+t/2 vs decreasing share 3/4-t/2.
    def cumulative_source_a(t):
        return Fraction(3,4)*t*t+Fraction(1,2)*t**3-Fraction(3,4)*t**4
    half=Fraction(1,2)
    a=cumulative_source_a(half)
    assert cumulative_source_a(Fraction(1))==half and a!=half-a
    c=D("299792458")
    newton=D("6.67430e-11")
    mass1kg=newton/c**2
    one_joule=newton/c**4
    elab=[local_energy(mass1kg,mass1kg-one_joule,D(r))/one_joule for r in (1,2)]
    assert elab[0]>elab[1]>1
    return {"round":2349,"legacy_two_readings_only":{
            "radii":[10,30],"local_length_energies":list(map(printed,(e1,e2))),
            "inferred_initial_mass_length":printed(before),"inferred_final_mass_length":printed(after),
            "mass_drop":printed(loss),"held_out_annulus_mass_drop_difference":printed(loss-pay["annulus_mass"]),
            "third_radius":15,"predicted_third_local_energy":printed(third),
            "saved_third_energy":printed(pay["middle_local"]),"prediction_minus_saved":printed(third-pay["middle_local"]),
            "same_outgoing_frequency_ratios_inner_to_outer_before_after":[printed(root_f(m,r1)/root_f(m,r2)) for m in (before,after)],
            "whole_pulse_energy_outer_over_inner":printed(e2/e1),
            "independent_relative_gain_error_to_make_totals_equal":printed((e1-e2)/(e1+e2))},
            "same_inner_payment_with_absolute_outer_tolerance":printed(error),"compatible_models":alternatives,
            "one_kg_one_joule_1m_2m_scale":{"true_local_energy_difference_J":printed(elab[0]-elab[1]),
                 "relative_gain_error_to_erase":printed((elab[0]-elab[1])/(elab[0]+elab[1]))},
            "split_ledgers":{"A_fraction_of_full_loss_at_half_in_two_histories":[str(a),str(half-a)],
                 "total_observed_fraction_at_half":str(half),"final_A_in_each":str(half)},
            "measurement":"1860 saved model holdout; no new physical measurements"}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    with localcontext() as ctx:
        ctx.prec=90
        raw=(json.dumps(calculate(),indent=2,allow_nan=False)+"\n").encode()
    out=HERE/"independent_results.json"
    if args.check:
        if out.read_bytes()!=raw:
            raise SystemExit("2349 independent mismatch")
    else:
        with out.open("xb") as fp:
            fp.write(raw)
    print("2349 independent",sha256(raw).hexdigest()[:12])
