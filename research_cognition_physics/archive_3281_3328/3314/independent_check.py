"""Compute the signed two-particle cut and reconstruct the subtracted scalar mixing."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE = Path(__file__).resolve().parent
P = json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8"))
METRIC = np.diag([1.,-1.,-1.,-1.])
POL = np.diag([-1.,-1.,2.])/math.sqrt(6)


def cut_direct(t, xi, nodes, weights):
    m = P["charged_mass"]
    s = t*m*m
    q = np.array([math.sqrt(s),0.,0.,0.])
    momentum = math.sqrt(s/4-m*m)
    theta_tensor = np.outer(q,q)-METRIC*s
    scalar, tensor = 0.,0.
    for x, w in zip(nodes,weights):
        leg = np.array([q[0]/2,momentum*math.sqrt(1-x*x),0.,momentum*x])
        other = q-leg
        vertex = (-np.outer(leg,other)-np.outer(other,leg) + METRIC*(leg@METRIC@other+m*m)
                  + xi*theta_tensor)
        assert np.max(abs(q@METRIC@vertex)) < 1e-10
        space = vertex[1:,1:]
        scalar += w/2*np.trace(space)/(3*s)
        tensor += w/2*np.sum(POL*space)/s
    assert abs(tensor) < 1e-12
    return math.sqrt(1-4/t)*scalar


def dispersive(z,xi,nodes,weights):
    if z <= -4:
        raise ValueError("real subthreshold or Euclidean argument required")
    beta=(nodes+1)/2
    cut=beta*(xi-1/3-(1-beta*beta)/6)
    return weights@(z*beta*cut/(4+z*(1-beta*beta)))


def calculate():
    nodes,weights=leggauss(P["quadrature_order"])
    x=(nodes+1)/2
    pair=x*(1-x)
    m = P["charged_mass"]
    u=-2*m*math.sqrt(P["lambda"])
    assert P["neutral_mass"]==m
    cut_grid=P["pair_invariant_mass_squared_over_m_squared"]
    z_grid=P["euclidean_z_including_subthreshold_continuation"]
    records=[]
    for xi in P["improvements"]:
        d=np.array([cut_direct(t,xi,nodes,weights) for t in cut_grid])
        t=np.asarray(cut_grid)
        expected=np.sqrt(1-4/t)*(xi-1/3-2/(3*t))
        assert np.max(abs(d-expected)) < 1e-13
        values={z:dispersive(z,xi,nodes,weights) for z in z_grid}
        for z,h in values.items():
            param=weights@((xi-2*pair)*np.log1p(z*pair))/2
            assert abs(h-param) < 3e-14
        # At fixed subtraction, the following two combinations also kill a local slope.
        beyond_linear=[values[z]-z*values[1]+(z-1)*values[0] for z in (4,9)]
        records.append({"xi":xi,"cut_ordered_by_input_t":d.tolist(),"H_ordered_by_input_z":list(values.values()),
                        "Hprime_zero":xi/6-1/15,"H_second_power_coefficient":1/140-xi/60,
                        "linear_counterterm_free_at_z4_z9":beyond_linear,
                        "physical_F_on_shell_minus_F_at_zero_if_no_higher_derivatives":
                        u*values[-1]/(16*math.pi**2)})
    # At the special UV weight the unsubtracted moment of the cut is finite.
    beta=(nodes+1)/2
    hinf=weights@(-beta**2/6)
    assert abs(hinf+1/9)<1e-13
    xi=P["interference_material_xi"]
    asymmetries=[]
    for t in (6.,16.):
        beta=math.sqrt(1-4/t)
        amplitude=cut_direct(t,xi,nodes,weights)/beta
        plus,minus=(1+amplitude)**2,(1-amplitude)**2
        asymmetries.append({"t":t,"mean_scalar_vertex":amplitude,"pair_rate_asymmetry":(plus-minus)/(plus+minus)})
    assert asymmetries[0]["pair_rate_asymmetry"] < 0 < asymmetries[1]["pair_rate_asymmetry"]
    return {"u":u,"cuts_and_subtracted_shapes":records,"H_at_infinity_for_xi_one_third":hinf,
            "matched_pair_source_readouts":asymmetries}


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    return 0. if abs(x)<1e-13 else float(f"{x:.9g}")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    report=rounded(calculate())
    path=HERE/"independent_results.json"
    if args.check:
        assert report==json.loads(path.read_text(encoding="utf-8"))
        print("3314 independent two-body cut and subtracted dispersion checks passed")
    else:
        path.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
