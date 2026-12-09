"""Fixed crossing-energy real-Compton geometry and pole-residue identifiability."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def calc():
    opts=json.loads((HERE/"independent_inputs.json").read_bytes())
    masses=json.loads((HERE/"inputs.json").read_bytes())["masses_GeV"]
    m,M=masses["pi0"],masses["p"]
    nu=opts["nu_lab_GeV"]
    x=np.array(opts["minus_t_over_mpi2"])
    def geometry(y):
        inv=y*m*m
        incoming=nu+inv/(4*M)
        outgoing=nu-inv/(4*M)
        cosine=1-inv/(2*incoming*outgoing)
        assert -1<cosine<1 and incoming < m+m*m/(2*M)
        np.testing.assert_allclose(outgoing, incoming/(1+incoming*(1-cosine)/M),rtol=2e-14)
        return [incoming*1000,outgoing*1000,np.degrees(np.arccos(cosine))]
    def design(y):
        return np.column_stack([1/(1+y),np.ones(len(y)),y])
    A=design(x)
    weights=np.linalg.inv(A)[0]
    np.testing.assert_allclose(weights@A,[1,0,0],atol=5e-15)
    systematic_factor=np.prod(1+x)/2
    values=A@np.array([1.,.13,-.20])
    err=opts["assumed_absolute_per_amplitude_error"]
    residues=[weights@(values+err*np.array(bits)) for bits in itertools.product([-1,1],repeat=3)]
    # The second-divided-difference remainder bound is saturated by a quadratic background.
    tol=opts["illustrative_background_second_derivative_limit"]
    np.testing.assert_allclose(weights@(values+tol*x*x/2)-1,systematic_factor*tol)
    h=opts["holdout_x"]
    s=opts["unobservable_offshell_slope"]
    grid=np.r_[x,h,np.linspace(0,2,51)]
    direct=1/(1+grid)+.13-.20*grid
    shifted=(1+(1+grid)*s*(1+grid/2))/(1+grid)+.13-.20*grid-s*(1+grid/2)
    assert np.max(abs(shifted-direct))<5e-15
    # A quadratic regular function fits any error in residue on exactly three points.
    diff=np.polynomial.polynomial.polyfit(x, -.5/(1+x),2)
    new_at_hold=1.5/(1+h)+.13-.20*h+np.polynomial.polynomial.polyval(h,diff)
    return {"incident_outgoing_MeV_and_angle_degrees":[geometry(y) for y in x],
            "weights_extracting_residue":weights.tolist(),
            "noise_amplification":sum(abs(weights)),"residue_range_given_readout_only":[min(residues),max(residues)],
            "error_factor_for_background_curvature":systematic_factor,
            "additional_error_given_assumed_curvature_limit":systematic_factor*tol,
            "holdout_incident_outgoing_MeV_and_angle_degrees":geometry(h),
            "holdout_difference_for_deltaR_half_matched_by_quadratic_at_three_points":
                new_at_hold-(1/(1+h)+.13-.20*h)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    values=calc()
    target=HERE/"independent_results.json"
    if parser.parse_args().check:
        saved=json.loads(target.read_bytes())
        assert saved.keys()==values.keys()
        for k in values:
            np.testing.assert_allclose(saved[k],values[k],rtol=5e-12,atol=1e-13)
    else:
        target.write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
    print("3268 independent: physical recoil kinematics and pole/background ambiguity verified")
