"""Joint quantum dynamics of two positions of the neutral support and a retained field mode."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"independent_inputs.json").read_bytes())


def kernels(moments, lam):
    i0,i1,i2 = moments
    s = lam**2
    electric = 2*i0/3 + (s-1/3)*i1
    mag = electric + (s-1/3)*i1 + ((s-1)**2-4/3)*i2
    return electric,mag


def spectrum(ref, cutoff, tunnel):
    m = np.sum(ref["per_flavor_moments"],axis=0)
    center = ref["three_species_lambda"]
    base = kernels(m, center)[0]
    sides = [center-CFG["delta_lambda"],center+CFG["delta_lambda"]]
    assert sides[0] > 0 and sides[1] < 1
    coefficients = [[base/kernels(m,l)[0],kernels(m,l)[1]/base] for l in sides]
    frequencies = [math.sqrt(a*b) for a,b in coefficients]
    bias = -.5*(frequencies[1]-frequencies[0])
    offdiag = np.diag(np.sqrt(np.arange(1,cutoff,dtype=float)),1)
    position = (offdiag+offdiag.T)/math.sqrt(2)
    double = offdiag @ offdiag
    def photons(side):
        kinetic,potential = coefficients[side]
        return (np.diag((kinetic+potential)*(2*np.arange(cutoff)+1)) +
                (potential-kinetic)*(double+double.T))/4 + side*bias*np.eye(cutoff)
    coupling = -tunnel*np.eye(cutoff)
    ham = np.block([[photons(0),coupling],[coupling,photons(1)]])
    drive = np.kron(np.eye(2),position)
    sectors = []
    for parity in (0,1):
        idx = np.flatnonzero(np.tile(np.arange(cutoff)%2,2)==parity)
        ee,vv = np.linalg.eigh(ham[np.ix_(idx,idx)])
        states = np.zeros((2*cutoff,len(ee)))
        states[idx,:] = vv
        sectors.append((ee,states))
    es,vs = sectors[0]
    eo,vo = sectors[1]
    init = vs[:,0]
    amps = vo.T @ drive @ init
    weights = abs(amps)**2
    right = (abs(vo[cutoff:,:])**2).sum(axis=0)
    assert weights[0] > .1 and weights[0]+weights[1]>.999*sum(weights)
    assert abs(np.linalg.norm(drive@init)**2-sum(weights)) < 2e-14
    split = eo[1]-eo[0]
    return {"J":ref["J"],"lambda_left_right":sides,"soft_frequencies_relative":frequencies,
            "auxiliary_right_well_bias":bias,"calibrated_tunnel":tunnel,
            "even_ground_p_right":sum(abs(init[cutoff:])**2),"two_odd_p_right":right[:2].tolist(),
            "transition_frequencies":(eo[:2]-es[0]).tolist(),"port_line_weights":weights[:2].tolist(),
            "fraction_of_total_in_first":weights[0]/sum(weights),"odd_splitting":split,
            "minimum_time_for_2pi_line_separation_original_units":
                2*math.pi/(split*CFG["dimensionless_q"]*ref["J"])}


def same(x, y):
    if isinstance(x, dict):
        return x.keys()==y.keys() and all(same(x[k],y[k]) for k in x)
    if isinstance(x, list):
        return len(x)==len(y) and all(same(a,b) for a,b in zip(x,y))
    return math.isclose(x,y,rel_tol=2e-8,abs_tol=2e-10)


def run():
    table=json.loads((HERE/CFG["previous_response"]).read_bytes())
    out=[]
    for ref in table:
        for tunnel in (CFG["tunnel_over_soft_frequency"],CFG["other_tunnel"]):
            a,b=[spectrum(ref,n,tunnel) for n in CFG["photon_cutoffs"]]
            assert same(a,b)
            assert b["two_odd_p_right"][0] < b["even_ground_p_right"] < b["two_odd_p_right"][1]
            out.append(b)
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    result=run()
    dest=HERE/"independent_results.json"
    if check:
        assert same(result,json.loads(dest.read_bytes()))
        print("3513 joint finite support and field spectrum, port strengths and position readouts checked")
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
