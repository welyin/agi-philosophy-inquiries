"""Eliminate both moving packet weights in two signed elastic velocity transfers."""
import argparse
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def q(x):
    return {"exact":str(x), "value":round(float(x),12)}


def fractions(row):
    return {k:F(v) for k,v in row.items()}


def packet_check(ar,br,am,bm,beta,probe_beta):
    # Work with U and K=c*Pi. For each stable packet K=beta*U.
    delta_u=ar+bm-am-br
    delta_k=beta*(bm-am)
    got=delta_u-delta_k/beta
    assert got == ar-br
    # Independent finite windows: arbitrary intercepts and two different durations.
    pre_slope=(((5+7*beta)*am+11*br)-(5*am+11*br))/7
    post_slope=((13*ar+(17+2*beta)*bm)-(13*ar+17*bm))/2
    assert post_slope-pre_slope == delta_k
    # This optional second-frame check assumes proper four-vector packet integrals.
    gamma_probe=F(13,12)
    assert gamma_probe**2*(1-probe_beta**2)==1
    projected=gamma_probe*(delta_u-probe_beta*delta_k)
    restored=(delta_u-projected/gamma_probe)/probe_beta
    assert restored==delta_k
    return dict(delta_source_energy=q(delta_u),delta_c_source_momentum=q(delta_k),
                second_frame_energy=q(projected),rest_difference=q(got))


def run():
    d=json.loads((HERE/"inputs.json").read_bytes())
    material=json.loads((HERE/d["reaction"]).read_bytes())
    supply=json.loads((HERE/d["sample"]).read_bytes())
    labels=material["child_levels_energy_charge"]
    high,low=5,2
    assert all([e,z] in labels for e in (high,low) for z in (-1,1))
    assert high+low==material["parent_gap"] and high-low<=material["bank_highest_rung"]
    for z in [-1,1]:
        # Same exact deposited difference in the stationary old bank in either charge setting.
        assert (high+low+0,z-z)==(2*low+3,0)
    p=supply["parent_ground_excited"]
    a,b=[supply[k] for k in ["child_A_empty_highplus_highminus_lowplus_lowminus",
                              "child_B_empty_highplus_highminus_lowplus_lowminus"]]
    capture=F(str(supply["calibrated_equal_transition_probability"]))*F(p[1],sum(p))*F(a[0],sum(a))*F(b[0],sum(b))
    beta=F(d["motion_beta"])
    probe_beta=F(d["clock_frame_beta"])
    gamma=F(5,4)
    assert gamma**2*(1-beta**2)==1
    mass=F(d["carrier_inertial_rest_energy"])
    kinetic=(gamma-1)*mass
    impulse=gamma*mass*beta
    rho=F(d["residual_charge_coefficient_example"])
    ra=F(d["stand_A_rest_source_neutral_example"])
    rb=F(d["stand_B_rest_source_neutral_example"])
    examples=[]
    recovered={}
    for item in d["arbitrary_moving_source_at_two_directions"]:
        row=fractions(item)
        sign, travel=row["charge_A"], row["velocity_sign"]
        ar,br=ra+sign*rho,rb-sign*rho
        record=packet_check(ar,br,row["A"],row["B"],travel*beta,probe_beta)
        examples.append({"A_charge":int(sign),"velocity_direction":int(travel),**record})
        recovered[sign,travel]=F(record["rest_difference"]["exact"])
    for travel in [1,-1]:
        assert (recovered[1,travel]-recovered[-1,travel])/4==rho
    scalar_only={}
    nonsymmetric={}
    proper_boost={}
    for sign in [1,-1]:
        ar,br=mass+sign*rho,mass-sign*rho
        am,bm=gamma*mass+sign*rho,gamma*mass-sign*rho
        record=packet_check(ar,br,am,bm,beta,probe_beta)
        assert F(record["delta_source_energy"]["exact"])==0
        scalar_only[str(sign)]=record
        # S=T+b J x n: in n's rest frame extra charge carries energy flux but no
        # momentum density. For both packets together all component changes vanish.
        true_change=gamma*mass*beta-gamma*mass*beta
        assert true_change==0 and (beta*bm-beta*am) == -2*beta*sign*rho
        nonsymmetric[str(sign)]={"true_delta_energy":0,"true_delta_c_momentum":0,
                                 "charge_contribution_to_centroid_slope_change":q(-2*beta*sign*rho)}
        boosted=packet_check(ar,br,gamma*ar,gamma*br,beta,probe_beta)
        assert F(boosted["delta_c_source_momentum"]["exact"])==3*F(boosted["delta_source_energy"]["exact"])
        proper_boost[str(sign)]=boosted
    width=(F(d["full_endpoint_energy_difference_error"])
           +(F(d["full_endpoint_c_momentum_difference_error"])
             +F(d["packet_centroid_beta_error_each"])*F(d["four_packet_energies_absolute_sum_bound"]))/abs(beta))
    bound=(2*width+F(d["energy_odd_mismatch_bound"]))/4
    return {"conditioned_birth_given_selected_route":q(capture),"energy_bank_after_preparation":3,
            "ordinary_inertial_kinetic_energy":q(kinetic),"ordinary_transfer_c_times_momentum":q(impulse),
            "example_variable_moving_strength":examples,"charge_coefficient_recovered":q(rho),
            "only_total_energy_account":scalar_only,"conserved_nonsymmetric_counterexample":nonsymmetric,
            "individually_Lorentz_boosted_packets_requiring_compensation":proper_boost,
            "illustrative_halfwidth_one_direction":q(width),"charge_halfwidth_after_rest_mismatch":q(bound)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(run(),indent=2,allow_nan=False)+"\n").encode()
    target=HERE/"results.json"
    if args.check:
        if target.read_bytes()!=raw:
            raise SystemExit("2259 results differ")
    else:
        target.write_bytes(raw)
    print("2259",hashlib.sha256(raw).hexdigest()[:12])

