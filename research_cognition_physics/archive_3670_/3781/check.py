"""Charge, two different winding experiments and edge scaling in one finite sector space."""
import argparse
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def inner(a,b,diag):
    return sum((Fraction(i*j,d) for i,j,d in zip(a,b,diag,strict=True)),Fraction())


def sector_gates(cargo, injected, diag):
    labels = list(itertools.product(*(range(d) for d in diag)))
    index = {s:j for j,s in enumerate(labels)}
    size = len(labels)
    shift = np.zeros((size,size),dtype=complex)
    loop = np.zeros_like(shift)
    for j,s in enumerate(labels):
        target = tuple((x+y)%d for x,y,d in zip(s,injected,diag,strict=True))
        shift[index[target],j] = 1.
        loop[j,j] = np.exp(2j*np.pi*float(inner(cargo,s,diag)))
    identity = np.eye(size)
    assert np.allclose(shift.conj().T@shift,identity) and np.allclose(loop.conj().T@loop,identity)
    comm = loop@shift@loop.conj().T@shift.conj().T
    phase = np.trace(comm)/size
    assert np.allclose(comm,phase*identity)
    analytic = np.exp(2j*np.pi*float(inner(cargo,injected,diag)))
    assert abs(phase-analytic)<1.e-12
    return [round((1+float(z))/2,10) for z in (phase.real,phase.imag)]


def calculate(d):
    diag,t = d["K_diag"],d["t"]
    nu = inner(t,t,diag)
    rows=[]
    for cargo in d["mobile"]:
        q=inner(t,cargo,diag)
        g=inner(cargo,cargo,diag)
        delta=[u-v for u,v in zip(cargo,t,strict=True)]
        assert g-2*q+nu==inner(delta,delta,diag)
        ratio = d["temperature_ratio"]**float(2*g-2)
        rows.append({"cargo":cargo,"charge_e":str(q),"dimension_weak_tunnel":str(g),
            "winding_around_flux_turns_mod1":str(q%1),"self_winding_turns_mod1":str(g%1),
            "flux_loop_port_probabilities_xy":sector_gates(cargo,t,diag),
            "same_species_port_probabilities_xy":sector_gates(cargo,cargo,diag),
            "weak_backscatter_differential_conductance_ratio":round(ratio,10)})
    eps_q=Fraction(str(d["charge_halfwidth_e"]))
    eps_g=Fraction(str(d["self_phase_halfwidth_turn"]))
    assert d["independent_weak_tunnelling_relevance_in_finite_error_demo"]
    assert 0 < nu-eps_g < nu+eps_g < 1
    delta_cap=2*eps_q+eps_g
    assert delta_cap < Fraction(1,d["independent_det_upper_design"])
    large=[3,d["large_neutral_K_diagonal_example"]]
    almost=(1,1)
    assert inner(t,almost,large)==nu and 0<inner(almost,almost,large)-nu<=eps_g
    assert not all(v%k==0 for v,k in zip((0,1),large,strict=True))
    mixed_ratio=(rows[0]["weak_backscatter_differential_conductance_ratio"]+rows[1]["weak_backscatter_differential_conductance_ratio"])/2
    return {"nu":str(nu),"neutral_plus_charged_sector_count":math.prod(diag),"rows":rows,
        "distance_squared_upper":str(delta_cap),
        "positive_norm_lower_with_det_ceiling":str(Fraction(1,d["independent_det_upper_design"])),
        "unbounded_neutral_counterexample_self_turns":str(inner(almost,almost,large)),
        "two_equal_weight_channels_temperature_ratio":round(mixed_ratio,10)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    opt=parser.parse_args()
    out=calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf-8-sig")))
    path=HERE/"results.json"
    if opt.check:
        assert out==json.loads(path.read_text(encoding="utf-8"))
        print("3781 exact charge, finite sector operations and scaling holdout verified")
    else:
        path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
