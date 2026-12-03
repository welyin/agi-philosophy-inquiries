"""Opposite-corner delivery through an undirected charged square on the 2608 field."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def full_matrix(phase, m):
    h = np.diag([0,m,0,-m]).astype(complex)
    for i,j,weight in [(0,1,1),(1,2,np.exp(1j*phase)),(2,3,1),(3,0,1)]:
        h[j,i]=-weight
        h[i,j]=-np.conj(weight)
    return h


def direct(phase,m,t):
    eigenvalues,vectors=np.linalg.eigh(full_matrix(phase,m))
    u=(vectors*np.exp(-1j*t*eigenvalues))@vectors.conj().T
    return np.abs(u)**2


def corner(angles,m,t):
    """Cayley-Hamilton, in units J=hbar=1. Positive m keeps the roots separated."""
    total=4+m*m
    product=4*np.sin(angles/2)**2
    discriminant=np.sqrt(total*total-4*product)
    high=np.sqrt((total+discriminant)/2)
    low=np.sqrt(2*product/(total+discriminant))
    b=(np.cos(high*t)-np.cos(low*t))/discriminant
    d=t*(np.sinc(high*t/np.pi)-np.sinc(low*t/np.pi))/discriminant
    even=b*np.cos(angles/2)
    odd=m*d*np.sin(angles/2)
    return np.array([4*(even+odd)**2,4*(even-odd)**2])


def surface(width,faces,angle,exponent,size):
    amplitudes=np.sqrt(2/(width+1))*np.sin(np.pi*(np.arange(width)+1)/(width+1))
    overlaps=np.correlate(amplitudes,amplitudes,mode="full")[width-1:]
    phi=2*np.pi*np.arange(size)/size
    harmonics=np.arange(1,width)
    density=(1+2*(overlaps[1:]**exponent)@np.cos(np.outer(harmonics,phi-angle)))/size
    assert abs(density.sum()-1)<1e-12 and density.min()>-1e-12
    assert abs(density@np.exp(1j*phi)-np.exp(1j*angle)*math.cos(np.pi/(width+1))**exponent)<1e-12
    return phi,density


def rounded(value):
    if isinstance(value,dict):
        return {k:rounded(v) for k,v in value.items()}
    if isinstance(value,list):
        return [rounded(v) for v in value]
    if isinstance(value,(float,np.floating)):
        return float(format(value,".11g"))
    return value


def run(data):
    width,faces=data["source_width"],data["faces"]
    m=data["detuning_over_J"]
    theta=2*math.pi/faces
    n=data["electric_guard_extra_steps"]
    guard=width-1+n
    max_bank_shift=4*guard**2
    read_success=1-2*max_bank_shift/data["compensation_bank_width"]
    full_acceptance=data["source_preparation_acceptance"]*read_success
    readings={}
    for name,exponent in (("nonroot",1),("root",faces-1)):
        examples=[]
        for t in data["times_in_hbar_over_J"]:
            previous=None
            for size in data["phase_grid_sizes"]:
                assert size>width-1+2*n
                angles,weights=surface(width,faces,theta,exponent,size)
                corner_prob=corner(angles,m,t)@weights
                if previous is not None:
                    assert max(abs(corner_prob-previous))<1e-12
                previous=corner_prob
                inverse=corner(-angles,m,t)@weights
                assert max(abs(inverse-corner_prob[::-1]))<1e-12
            full=np.zeros((4,4))
            for angle,weight in zip(angles,weights):
                full+=weight*direct(angle,m,t)
            assert abs(full[2,0]-corner_prob[0])<1e-11
            assert abs(full[0,2]-corner_prob[1])<1e-11
            assert np.max(abs(full.sum(axis=1)-1))<1e-11
            delta=float(corner_prob[0]-corner_prob[1])
            hop_time=2*t
            norm_error=2*hop_time**(n+1)/math.factorial(n+1)/(1-hop_time/(n+2))
            examples.append({"Jt_over_hbar":t,"A_to_C":float(corner_prob[0]),"C_to_A":float(corner_prob[1]),
                             "signed_difference":delta,"difference_per_initial_source_start":full_acceptance*delta,
                             "other_two_ends_imbalance_for_A":float(sum(full[j,0]-full[0,j] for j in (1,3))),
                             "guard_difference_error_upper":4*norm_error})
        readings[name]=examples
    tol=2e-12
    for phi in np.linspace(-math.pi,math.pi,31):
        for t in [0.17,1.5]:
            p=direct(phi,m,t)
            assert np.max(abs(direct(phi,0,t)-direct(phi,0,t).T))<tol
            assert np.max(abs(direct(-phi,-m,t)-p))<tol
            assert np.max(abs(direct(-phi,m,t)-p.T))<tol
            for cmp in (full_matrix(-phi,m),full_matrix(phi,-m)):
                assert np.max(abs(np.linalg.eigvalsh(cmp)-np.linalg.eigvalsh(full_matrix(phi,m))))<tol
    small_t=0.025
    one=corner(np.array([theta]),m,small_t)[:,0]
    coefficient=(one[0]-one[1])/small_t**5
    ideal=2*m*math.sin(theta)/3
    assert abs(coefficient/ideal-1)<0.001
    root_signal=readings["root"][-1]["difference_per_initial_source_start"]
    # Two independent equal-sized Bernoulli arms; Hoeffding on their difference.
    trials=math.ceil(math.log(1/0.05)/root_signal**2)
    return rounded({"field_angle":theta,"guard_abs_electric_per_active_edge":guard,
                    "read_bank_max_shift":max_bank_shift,"read_bank_success":read_success,
                    "one_write_and_read_acceptance":full_acceptance,"branches":readings,
                    "short_time_check":{"Jt_over_hbar":small_t,"single_phase_numeric":coefficient,
                                        "limit":ideal},"all_positions_charge_conjugation_and_reciprocity_checks":True,
                    "ideal_sign_misclassification_bound_0_05_samples_per_direction":trials})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=json.dumps(run(json.loads((HERE/"inputs.json").read_text(encoding="utf8"))),sort_keys=True,indent=2)+"\n"
    path=HERE/"results.json"
    if args.check:
        if path.read_text(encoding="utf8")!=out:
            raise SystemExit("2612 primary differs")
    else:
        path.write_text(out,encoding="utf8")
    print("2612 primary",hashlib.sha256(out.encode()).hexdigest()[:12])
