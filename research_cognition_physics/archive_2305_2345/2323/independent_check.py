"""Check the unobserved active multipole of the paid degenerate doublet."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_bytes())


def unitary(h,t):
    eigen,basis=np.linalg.eigh(h)
    return (basis*np.exp(-1j*eigen*t))@basis.conj().T


def number(x):
    x=round(float(x),8)
    return x if x else 0.


def calculate():
    old=read("../../archive_1930_1965/1942/independent_results.json")
    demonstration=read("../2322/results.json")
    assert old["LLR_published_working_limit_with_factor_5"]==3.9e-14
    assert old["LLR_normal_points_1970_2022"]==30172
    axis=demonstration["forward_reverse"]
    k=axis["geometry_contrast"][0]
    xyz=np.array([r["single_site_walsh"][0]/k for r in axis["rows"]])
    np.testing.assert_allclose(xyz,[.08,-.12,.18],atol=2e-7)
    x,y,d=.08,-.12,.18
    u,v=.5+d,.5-d
    cap=min(math.sqrt(u*v),math.sqrt((1-u)*(1-v)))
    z=x-1j*y
    identity=np.eye(2)

    def parts(offdiag):
        a=np.array([[u,offdiag],[np.conj(offdiag),v]])
        return a,identity-a

    for offdiag in [0,z,cap*1j,cap*np.exp(.3j)]:
        a,b=parts(offdiag)
        assert min(np.linalg.eigvalsh(a))>=-1e-12 and min(np.linalg.eigvalsh(b))>=-1e-12
        np.testing.assert_allclose(a+b,identity)
    assert min(np.linalg.eigvalsh(parts(1.001*cap)[0]))<0
    pauli=[np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1,-1])]
    def signal(offdiag):
        a,b=parts(offdiag)
        # Difference of the two geometry weights kA-kB only; the scalar cancels.
        local=.73*b+(.73+k)*a
        return [np.trace(local@p).real/2 for p in pauli]
    signals=[signal(0),signal(z)]
    np.testing.assert_allclose(signals[1],[r["single_site_walsh"][0] for r in axis["rows"]],atol=9e-8)
    # Hilbert space = one Al mode, one Fe mode, a full two-state Rb probe,
    # and the paid engineered exchange doublet. A common baseline may mix
    # both Rb states but never creates that new apparatus during a gravity run.
    prior=np.diag([1,2,3,4,5,5]).astype(complex)
    prior[2,3]=.3j
    prior[3,2]=-.3j
    diff=np.zeros_like(prior)
    diff[4:,4:]=k*(parts(z)[0]-parts(0)[0])
    old_embedding=np.eye(6)[:,:4]
    np.testing.assert_allclose(diff@old_embedding,0)
    for t in (0.1,1.,4.):
        np.testing.assert_allclose((unitary(prior+diff,t)-unitary(prior,t))@old_embedding,0,atol=2e-13)
    first=np.array([1.,np.exp(.17j)])/np.sqrt(2)
    return {
        "round":2323, "lunar_limit_on_Al_Fe_ratio_difference":old["LLR_published_working_limit_with_factor_5"],
        "lunar_model_sources":[old["sources"]["LLR"]],"paid_doublet_gap_in_Delta":demonstration["resonant_contact"]["resonant_storage_gap"],
        "chosen_local_diagonal_masses_in_total_mass_units":[number(u),number(v)],
        "sharp_absolute_offdiagonal_radius_in_those_units":number(cap),
        "two_indistinguishable_prior_data_models_local_offdiagonal":[[0,0],[x,-y]],
        "one_site_XYZ_walsh_predicted_by_these_models":[list(map(number,row)) for row in signals],
        "coherent_expectation_at_phase_0p17_model_difference":number(np.vdot(first,diff[4:,4:]@first).real),
        "rank_prior_observation_along_target_real_imag":0,
        "rank_of_two_same_doublet_calibrated_quadratures":2,
        "experimental_target_information":False,
    }


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    data=(json.dumps(calculate(),indent=2,allow_nan=False)+"\n").encode()
    path=HERE/"independent_results.json"
    if cli.parse_args().check:
        if data!=path.read_bytes():
            raise SystemExit("2323 independent result mismatch")
    else:
        with path.open("xb") as out:
            out.write(data)
    print("2323 independent",sha256(data).hexdigest()[:12])
