"""Finite resonant strain, two energy manifolds and original finite-bank holdouts."""
import argparse
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def explicit_matrix(incoming, singular, scale):
    # Mix right/left multiplicity bases.  Color indices are Gauss contracted.
    row=np.arange(5)[:,None]
    col=np.arange(3)[None,:]
    left=np.exp(2j*np.pi*row*col/5)/np.sqrt(5)
    v=np.arange(3)
    right=np.exp(2j*np.pi*v[:,None]*v[None,:]/3)/np.sqrt(3)
    block=left@np.diag(singular)@right.conj().T
    g=np.block([[np.zeros((3,3)),block.conj().T],[block,np.zeros((5,5))]])
    ev,basis=np.linalg.eigh(g)
    u=(basis*np.exp(-1j*scale*ev))@basis.conj().T
    t=u[3:,:3] if incoming=="low" else u[:3,3:]
    assert np.allclose(u.conj().T@u,np.eye(8))
    return np.linalg.norm(t)**2


def clean(data):
    if isinstance(data,dict):
        return {k:clean(v) for k,v in data.items()}
    if isinstance(data,list):
        return [clean(v) for v in data]
    if isinstance(data,float):
        return round(data,11) or 0.0
    return data


def run():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    prior=json.loads((HERE/cfg["reference"]).read_text(encoding="utf-8"))["models"][cfg["material_spectrum"]]
    bank=json.loads((HERE.parent/"2418"/"inputs.json").read_text(encoding="utf-8"))
    spec=bank["flux_multiplicities"][cfg["material_spectrum"]]
    assert [spec["1"],spec["3"]] == [cfg["link_low_copies"],cfg["link_high_copies"]]
    z4,z6=prior["four_total"],prior["six_total"]
    def shell(j):
        return math.comb(bank["reservoir_sites"],bank["total_quanta"]-j)
    l4,h4=[shell(2+m) for m in (1,3)]
    l6,h6=[2*shell(2+m)+4*shell(3+m) for m in (1,3)]
    assert (l4,h4,l6,h6)==(560,16,1600,36)
    fwd,stim=[F(v*z4,l4*z6) for v in (l6,h6)]
    examples=[]
    for angles in cfg["singular_pulse_angles_pi_units"]:
        singular=np.pi*np.array(angles)
        def transfer(s):
            q=float(np.sum(np.sin(s*singular)**2))
            assert all(abs(q-explicit_matrix(arm,singular,s))<1e-12 for arm in ("low","high"))
            return q
        q,qa=transfer(1),transfer(math.sqrt(2))
        cal=[l4*q/z4,l4*qa/z4]
        p0,p2=l6*q/z6,h6*qa/z6
        assert abs(p0-float(fwd)*cal[0])+abs(p2-float(stim)*cal[1])<1e-13
        mechanical_change=p2-p0
        delta=cfg["example_delta_in_hbar_per_time"]
        assert abs(mechanical_change*2*delta + 2*delta*(p0-p2))<1e-13
        examples.append({"Q_tau_and_Q_sqrt2tau":[q,qa],"four_absorption_short_and_long":cal,
                         "six_final_phonon_zero_one_two":[p0,1-p0-p2,p2],
                         "six_spontaneous_emission_for_vacuum_input":h6*q/z6,
                         "mean_link_gain_in_units_two_delta":p0-p2,
                         "endpoint_cross_momentum_change_per_mu_hbar_omega":-mechanical_change})
    assert abs(examples[0]["four_absorption_short_and_long"][0]-examples[1]["four_absorption_short_and_long"][0])<1e-13
    source=cfg["observed_chu_2018"]
    g=source["g_over_2pi_kHz"]
    eg=source["g_over_2pi_uncertainty_kHz"]
    swap=250/g
    return clean({"four_low_high_weights_per_copy":[l4,h4],"six_low_high_weights_per_copy":[l6,h6],
            "zero_and_two_count_transfer_coefficients":[str(fwd),str(stim)],
            "matched_absorption_over_vacuum_emission_for_nonzero_Q":[str(F(l4,h4)),str(F(l6,h6))],
            "synthetic_examples":examples,
            "chu_2018":{"single_ideal_swap_us":swap,"two_manifold_swap_us":swap/math.sqrt(2),
                         "single_ideal_swap_range_from_reported_rate_us":[250/(g+eg),250/(g-eg)],
                         "lifetime_over_single_ideal_swap":source["phonon_lifetime_us"]/swap,
                         "reported_nominal_single_preparation_other_occupations":1-source["after_one_phonon_preparation_fitted_number_population"]}})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=(json.dumps(run(),indent=2,allow_nan=False)+"\n").encode()
    out=HERE/"results.json"
    if args.check or out.exists():
        if out.read_bytes()!=data:
            raise SystemExit("results differ")
    else:
        with out.open("xb") as handle:
            handle.write(data)
    print("2422 main",hashlib.sha256(data).hexdigest()[:12])
