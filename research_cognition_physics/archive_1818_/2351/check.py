"""E1 two-radius, entanglement-independent aperture sampling and finite-payment noise."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from math import ceil, comb, log2
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def rounded(x):
    return float(f"{float(x):.11g}") if x!=0 else 0.


def cap_operator(v,t):
    # Integrate the transverse projector over the actual circular aperture, rather than inserting its closed form.
    seed=np.array([1.,0,0])
    a=np.cross(seed,v)
    a/=np.linalg.norm(a)
    b=np.cross(v,a)
    nodes,weights=np.polynomial.legendre.leggauss(6)
    result=np.zeros((3,3))
    for z,w in zip((1+t+(1-t)*nodes)/2,weights*(1-t)/2):
        for phi in 2*np.pi*np.arange(12)/12:
            n=z*v+np.sqrt(1-z*z)*(a*np.cos(phi)+b*np.sin(phi))
            result+=3*w*(np.eye(3)-np.outer(n,n))/48
    return result


def noise(n,r):
    return (2/(3*n)+4/(75*n*n)*sum((n-l)*r**l for l in range(1,n)))


def calculate():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    data=json.loads((HERE/cfg["legacy_two_radius_energies"]).read_bytes(),parse_float=str)["active_payment"]
    paid=F(data["inner_local"])
    outer=F(data["outer_local"])
    delta=2*(paid-outer)/(paid+outer)
    t=F(str(cfg["full_cap_cone_cosine"]))
    p=2*(1-t)
    axes=np.array([d for d in product((-1.,1.),repeat=3) if np.prod(d)>0])/np.sqrt(3)
    assert float(t)>np.cos(np.arccos(1/3)/2)
    capsets=[np.array([cap_operator(v,float(t)) for v in array]) for array in (axes,-axes)]
    mats=[np.sum(items,axis=0) for items in capsets]
    for mat in mats:
        np.testing.assert_allclose(mat,float(p)*np.eye(3),atol=1e-14)
    # A non-product three-mode state verifies the factorized class probabilities.
    ghz=np.zeros(27,complex)
    ghz[[0,13,26]]=np.exp(2j*np.pi*np.arange(3)/3)/np.sqrt(3)
    effects=[*mats,np.eye(3)-sum(mats)]
    probs=np.array([float(p),float(p),float(1-2*p)])
    for i,j,k in product(range(3),repeat=3):
        op=np.kron(np.kron(effects[i],effects[j]),effects[k])
        np.testing.assert_allclose((ghz.conj()@op@ghz).real,probs[i]*probs[j]*probs[k],atol=1e-14)

    n=cfg["narrowband_per_payment_example_limit"]
    # Flat energy within each station's window. Up to this n, one extra outer count always outweighs the energy difference.
    assert n*(paid/outer-1)/2<1
    tie=sum(comb(n,2*k)*comb(2*k,k)*p**(2*k)*(1-2*p)**(n-2*k) for k in range(n//2+1))
    sign_probability=(1+tie)/2-(1-2*p)**n
    alpha=F(str(cfg["one_sided_failure_probability"]))
    eta=F(str(cfg["maximum_per_bin_energy_over_its_mean"]))
    relative_var=(2+delta**2/2)/p-delta**2
    bounded_var=eta*(2+delta**2/2)/p-delta**2
    required=ceil((1-alpha)/alpha*relative_var/delta**2)
    required_bounded=ceil((1-alpha)/alpha*bounded_var/delta**2)
    assert required_bounded>=required>n
    memory=cfg["memory_example"]
    q=memory["retention"]
    rows=[{"photons":m,"independent_rms":rounded(np.sqrt(noise(m,0.))),
            "finite_memory_rms":rounded(np.sqrt(noise(m,q))),
            "persistent_axis_rms":rounded(np.sqrt(noise(m,1.)))} for m in memory["lengths"]]
    tcap=F(4,5)
    conditional_tag=(1+(tcap+tcap**2)/4)/2
    ca=cfg["calcium"]
    angular_difference=ca["manuscript_normalized_coincidences_at_22p5_and_67p5_deg"]
    calcium_delta=angular_difference[0]-angular_difference[1]-.25
    assert np.isclose(calcium_delta,ca["reported_delta"])
    ca_energy=6.62607015e-34*299792458/(ca["first_wavelength_nm"]*1e-9)
    return {"round":2351,"each_four_cap_probability":str(p),
            "polarization_independent_E1_operator_error":rounded(max(np.linalg.norm(m-float(p)*np.eye(3),2) for m in mats)),
            "per_payment":{"relative_difference_over_mean":rounded(delta),
                "129_count_sign_probability_flat_bins":rounded(sign_probability),
                "per_packet_lossless_source_photon_budget_for_95pct_cantelli_flat":required,
                "per_packet_budget_for_95pct_cantelli_energy_spread_1pct":required_bounded,
                "probability_of_no_report_at_129":rounded((1-2*p)**n)},
            "orientation_memory":{"lag_moments":[rounded(q**l/25) for l in (1,2,3)],
                "quadrupole_rms_example":rows,"persistent_infinite_rms":rounded(np.sqrt(2/75))},
            "partner_probe_for_two_orthogonal_caps":{"cone_cosine":str(tcap),
                "either_cap_probability":str(1-tcap),"optimal_correct_cap_from_daughter":str(conditional_tag),
                "infinitesimal_direction_quantum_mutual_information_bits":rounded(log2(3/2))},
            "author_polarization_observable_recalculated":rounded(calcium_delta),
            "first_551p3_nm_photon_energy_J":rounded(ca_energy),
            "numerics":"conditional source and sampling predictions; published calcium statistic is a separate experiment"}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    raw=(json.dumps(calculate(),indent=2,allow_nan=False)+"\n").encode()
    out=HERE/"results.json"
    if args.check:
        if out.read_bytes()!=raw:
            raise SystemExit("2351 result mismatch")
    else:
        with out.open("xb") as fp:
            fp.write(raw)
    print("2351",sha256(raw).hexdigest()[:12])
