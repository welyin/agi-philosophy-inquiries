"""Forward/counterflow link spectra from independent finite matrix calculations."""
import argparse
from fractions import Fraction as F
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def generators(n):
    """Hermitian traceless generators with tr(t_a t_b)=delta_ab/2."""
    result=[]
    for i in range(n):
        for j in range(i+1,n):
            r=np.zeros((n,n),complex)
            r[i,j]=r[j,i]=.5
            result.append(r)
            r=np.zeros((n,n),complex)
            r[i,j]=-.5j
            r[j,i]=.5j
            result.append(r)
    for k in range(1,n):
        r=np.zeros(n,complex)
        r[:k]=1
        r[k]=-k
        result.append(np.diag(r)/np.sqrt(2*k*(k+1)))
    gram=np.array([[np.trace(s @ t) for t in result] for s in result])
    assert np.allclose(gram,np.eye(n*n-1)/2)
    return result


def liouville_casimir(gens):
    n=len(gens[0])
    value=np.zeros((n*n,n*n),complex)
    for t in gens:
        comm=np.kron(t,np.eye(n))-np.kron(np.eye(n),t.T)
        value+=comm @ comm
    return value


def true_sectors():
    colour=[np.kron(t,np.eye(2)) for t in generators(3)]
    weak=[np.kron(np.eye(3),t) for t in generators(2)]
    pc=liouville_casimir(colour)/3
    pw=liouville_casimir(weak)/2
    adj=liouville_casimir(generators(6))/6
    eye=np.eye(36)
    for proj in [pc,pw,adj]:
        assert np.allclose(proj@proj,proj)
    assert np.allclose(pc@pw,pw@pc)
    projs=[(eye-pc)@(eye-pw),pc@(eye-pw),(eye-pc)@pw,pc@pw]
    assert np.allclose(sum(projs),eye) and np.allclose(adj,sum(projs[1:]))
    return projs,adj


def epsilon_bundle(seed):
    eps=np.zeros((6,)*6)
    for perm in itertools.permutations(range(6)):
        n=sum(a>b for i,a in enumerate(perm) for b in perm[i+1:])
        eps[perm]=(-1)**n / np.sqrt(math.factorial(6))
    assert np.isclose(np.linalg.norm(eps),1)
    rho=eps.reshape(6,-1) @ eps.reshape(6,-1).T
    assert np.allclose(rho,np.eye(6)/6)
    rng=np.random.default_rng(seed)
    q,_=np.linalg.qr(rng.normal(size=(6,6))+1j*rng.normal(size=(6,6)))
    q[:,0]/=np.linalg.det(q)
    moved=eps
    for index in range(6):
        moved=np.moveaxis(np.tensordot(q,moved,axes=(1,index)),0,index)
    assert np.allclose(eps,moved)
    return {"compensating_native_tickets":5,"local_singlet_bundle":6,
            "smallest_total_for_two_disjoint_locally_neutral_batches":12,
            "moving_ticket_reduced_density_eigenvalues":[str(F(1,6))]*6}


def echo(weights,energies,tau):
    amp=sum(float(w)*np.exp(-1j*float(e)*tau) for w,e in zip(weights,energies))
    return {"amplitude":[round(float(amp.real),12),round(float(amp.imag),12)],
            "probability":round(float(abs(amp)**2),12)}


def moments(weights,energies):
    mean=sum(w*e for w,e in zip(weights,energies))
    second=sum(w*e*e for w,e in zip(weights,energies))
    return [str(mean),str(second),str(second-mean**2)]


def run(config):
    projs,adj=true_sectors()
    dims=[round(np.trace(p).real) for p in projs]
    assert dims==[1,8,3,24]
    weights=[F(x,36) for x in dims]
    grain=config["bank_divisions_per_Delta"]
    e=F(config["fundamental_energy_in_grains"],grain)
    a=F(config["measured_colour_adjoint_energy_in_grains"],grain)
    b=F(8,3)*(e-F(4,9)*a)
    energies=[F(0),a,b,a+b]
    mixed=energies.copy()
    mixed[-1]+=F(config["countermodel_cross_energy_shift_in_grains"],grain)
    cost_six=e*F(72,35)
    clock=np.pi/2
    specs={}
    for name,en in [("product",energies),("mixed_stiffness",mixed)]:
        h=sum(float(x)*p for x,p in zip(en,projs))
        values=np.linalg.eigvalsh(h)
        assert np.allclose(np.sort(values),np.sort(np.repeat([float(x) for x in en],dims)))
        direct=np.mean(np.exp(-1j*values*clock))
        stats=echo(weights,en,clock)
        assert np.allclose([direct.real,direct.imag],stats["amplitude"])
        specs[name]={"energies_Delta":list(map(str,en)),"moments_mean_second_variance":moments(weights,en),
                     "bank_after_second_by_sector":[config["initial_bank_grains"]-int(x*grain) for x in en],
                     "finite_exposure":stats}
    simple_w=[F(1,36),F(35,36)]
    simple_en=[F(0),cost_six]
    specs["regular_SU6_casimir"]={"energies_Delta":list(map(str,simple_en)),
        "moments_mean_second_variance":moments(simple_w,simple_en),"finite_exposure":echo(simple_w,simple_en,clock),
        "bank_after_second_by_sector":[config["initial_bank_grains"]-int(x*grain) for x in simple_en],
        "arbitrary_scalar_adjoint_gap_all_times_lower":str(F(17,18)**2)}
    assert all((x*grain).denominator==1 and 0<=x*grain<=config["initial_bank_grains"]
               for x in energies+mixed+simple_en)
    assert round(np.trace(adj).real)==35
    assert np.isclose(float(F(65,324)),specs["product"]["finite_exposure"]["probability"])
    assert np.isclose(float(F(185,324)),specs["mixed_stiffness"]["finite_exposure"]["probability"])
    assert specs["product"]["moments_mean_second_variance"][0]==specs["regular_SU6_casimir"]["moments_mean_second_variance"][0]
    rank=sum(x*x for x in dims)
    min_native=[i for i in range(1,13) if i%3==2 and i%2==1]
    assert min_native==[5,11]
    return {"preparation":epsilon_bundle(config["numerical_seed_for_basis_change"]),
        "double_pass_sectors":["1,1","8,1","1,3","8,3"],"weights":list(map(str,weights)),
        "reachable_regular_link_dimensions":{
            "initial_vacuum":1,"after_first":36,"product_after_counterflow":rank,
            "product_union_with_first":int(rank+36),"simple_after_counterflow":1226,
            "simple_union_with_first":1262},
        "first_pass_energy_Delta":str(e),
        "bank_after_first_in_product_runs":config["initial_bank_grains"]-int(e*grain),
        "product_or_mixed_centres_after_step_fundamental_convention":[[0,0],[1,1],[0,0]],
        "separate_links_mean_energy_after_both_Delta":[str(F(8,9)*a),str(F(3,4)*b)],
        "joint_sector_and_vacuum_after_true_matched_QND_read":[str(w*w) for w in weights],
        "unread_QND_then_reverse_total_vacuum_probability":str(sum(w*w for w in weights)),
        "ideal_minimum_separation_from_scalar_single_SU6_in_this_return_test":str(F(17,18)**2-F(65,324)),
        "tested_models":specs}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    path=HERE/"results.json"
    if args.check:
        assert result==json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
