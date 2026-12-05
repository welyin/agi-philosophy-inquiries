"""Heat and geometry on one carrier; distinguish reversible energy from steady directed current."""
import argparse
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path
import numpy as np


HERE = Path(__file__).resolve().parent


def transition(states, material, boundary, schedule):
    matrix = []
    for i,j in states:
        t_m, t_b = material[j], boundary[i]
        flip_m = schedule * ((1-t_m)/8 if i else t_m)
        flip_b = (1-schedule) * (F(2,5)*(1-t_b) if j else t_b)
        row = [F(0)]*4
        row[states.index((1-i,j))] = flip_m
        row[states.index((i,1-j))] = flip_b
        row[states.index((i,j))] = 1 - flip_m - flip_b
        matrix.append(row)
    return matrix


def cycle_ratio(matrix):
    return math.prod(matrix[i][(i+1)%4] / matrix[(i+1)%4][i] for i in range(4))


def entropy(x):
    return -x*math.log(x) - (1-x)*math.log(1-x) + x*math.log(8)


def calculate():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    states = [tuple(s) for s in cfg["state_order_i_octet_j_six"]]
    h0, h1, hb = [F(*cfg[name]) for name in ("base_material_hot_odds", "shifted_material_hot_odds", "base_boundary_hot_odds")]
    # Predict the unmeasured boundary hot odds from the other three edges at one temperature.
    predicted = hb * h1/h0
    weights = [F(1), 8*h0, 8*h0*F(5,2)*predicted, F(5,2)*hb]
    pi = [w/sum(weights) for w in weights]
    material = [odds/(1+odds) for odds in (h0,h1)]
    boundary = [odds/(1+odds) for odds in (hb,predicted)]
    kernel = transition(states, material, boundary, F(*cfg["probability_of_material_contact"]))
    flow = [[p*q for q in row] for p,row in zip(pi,kernel)]
    assert all(flow[i][j]==flow[j][i] for i in range(4) for j in range(4))
    extra = F(*cfg["circulating_probability_per_edge"])
    biased = [row[:] for row in flow]
    for i in range(4):
        j=(i+1)%4
        biased[i][j]+=extra
        biased[j][i]-=extra
    driven = [[x/p for x in row] for row,p in zip(biased,pi)]
    assert min(x for row in driven for x in row)>=0
    for i in range(4):
        assert sum(biased[i])==sum(r[i] for r in biased)==pi[i]
        for j in range(4):
            assert flow[i][j]+flow[j][i]==biased[i][j]+biased[j][i]
    assert cycle_ratio(kernel)==1 < cycle_ratio(driven)

    geom = json.loads((HERE.parent/"../archive_1818_1854/1827/results.json").read_bytes())
    returns=[geom["four_leg_return_all_three_models"],geom["six_leg_two_body"]]
    s=F(8,9)
    p_long=pi[2]+pi[3]
    p_recoil=s*(pi[0]+pi[3])
    both=s*(float(pi[0])*returns[0]+float(pi[3])*returns[1])
    prob_probe=sum(float(p)*returns[j] for p,(_,j) in zip(pi,states))
    gap, shifted, shell_gap = -math.log(h0), -math.log(h1), -math.log(hb)
    p_oct_four = float(pi[1]/(pi[0]+pi[1]))
    p_oct_six = float(pi[2]/p_long)
    bare_heat_slope=shell_gap+shifted*p_oct_six-gap*p_oct_four
    boundary_slope=math.log(2.5*(1-p_long)/p_long)
    conditional_matter_slope=entropy(p_oct_six)-entropy(p_oct_four)
    assert abs(bare_heat_slope-boundary_slope-conditional_matter_slope)<1e-12
    # Independently obtain the slopes by biasing the energy of the long configuration.
    def canonical(bias):
        w=np.array([float(p)*math.exp(-bias*j) for p,(_,j) in zip(pi,states)])
        w/=w.sum()
        energy=[gap*i+shell_gap*j+(shifted-gap)*i*j for i,j in states]
        return w[2]+w[3], np.dot(w,energy)
    b1,u1=canonical(-.0001)
    b0,u0=canonical(.0001)
    assert abs((u1-u0)/(b1-b0)-bare_heat_slope)<1e-10
    # Independently change the true two actuators. Compensate the geometry field so that
    # its full two-outcome distribution stays fixed, throughout the isothermal stroke.
    u=.1
    z0,z1=1+8*float(h0),1+8*float(h1)
    z0_new,z1_new=1+8*float(h0)*math.exp(u),1+8*float(h1)*math.exp(u)
    v=math.log(z0_new*z1/(z1_new*z0))
    w=np.array([float(p)*math.exp(u*i+v*j) for p,(i,j) in zip(pi,states)])
    w/=sum(w)
    assert abs(w[2]+w[3]-float(p_long))<1e-14
    ranks=np.array([2,16,40,5])
    initial=np.array(pi,dtype=float)
    heat=sum(initial*np.log(initial/ranks))-sum(w*np.log(w/ranks))
    bare=np.array([gap*i+shell_gap*j+(shifted-gap)*i*j for i,j in states])
    new=bare-np.array([u*i+v*j for i,j in states])
    work=np.dot(w,new)-np.dot(initial,bare)-heat
    assert abs(work+math.log(sum(initial*np.exp(bare-new))))<1e-13
    return {"equilibrium_in_clockwise_order": [str(x) for x in pi],
            "predicted_long_over_short_odds_with_octet":str(F(5,2)*predicted),
            "long_probability":str(p_long),"recoil_probability":str(p_recoil),
            "long_and_recoil_probability":str(s*pi[3]),
            "probe_return_probability":prob_probe,"probe_return_and_recoil":both,
            "independently_mismatched_return_and_recoil":prob_probe*float(p_recoil),
            "forward_over_reverse_four_step_path_equilibrium_driven":[str(cycle_ratio(kernel)),str(cycle_ratio(driven))],
            "driven_excess_forward_edges":str(2*extra),
            "beta_heat_per_increment_long_fraction":bare_heat_slope,
            "boundary_entropy_slope_nats":boundary_slope,
            "conditional_matter_entropy_slope_nats":conditional_matter_slope,
            "constant_full_area_distribution_stroke_u":u,
            "compensating_v":v, "constant_area_reversible_heat_over_kT":heat,
            "constant_area_work_on_joint_object_over_kT":work,
            "recoil_probability_at_end_of_constant_area_stroke":float(s)*(w[0]+w[3])}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args=parser.parse_args()
    rec=calculate()
    rec={k:round(v,11) if isinstance(v,float) else v for k,v in rec.items()}
    raw=(json.dumps(rec,indent=2)+"\n").encode()
    target=HERE/"results.json"
    if args.check:
        assert json.loads(target.read_bytes())==json.loads(raw)
    else:
        target.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
