"""Independent two-source-photon, supported-recoil and shared-rung calculation."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
Q = 64*2*math.pi/400
P = 16*2*math.pi/400
VACUUM = [.65/math.sqrt(3), .55/math.sqrt(3)]
TAU = 2.3


def diagonal(n1,n2,num_d):
    recoil=P-Q*(n1-n2)
    return recoil**2/200+.12*n2+.7*num_d


def symmetric(rung,shift):
    # Basis: two freely tagged cargos prepared symmetrically.
    labels=[(n1,n2,2-n1-n2) for n1 in range(3) for n2 in range(3-n1)
            if rung or n1+n2>0]
    h=np.diag([diagonal(*x)+shift*(x[2]==2) for x in labels])
    for j,(n1,n2,d) in enumerate(labels):
        for nu,ng in enumerate((n1,n2)):
            if not ng or (d==1 and not rung):
                continue
            dest=(n1-(nu==0),n2-(nu==1),d+1)
            i=labels.index(dest)
            # Independent factors for symmetric label states, photons, and material storage.
            value=VACUUM[nu]*math.sqrt(ng*(d+1))*math.sqrt(2+ng)*(1 if d==0 else rung)
            h[j,i]=h[i,j]=value
    return labels,h


def ordinal(rung):
    states=[x for x in itertools.product(range(3),repeat=2) if rung or x!=(2,2)]
    h=np.diag([diagonal(x.count(0),x.count(1),x.count(2)) for x in states])
    for j,x in enumerate(states):
        npos=2+x.count(0); nneg=2+x.count(1); mech=P-Q*(npos-nneg)
        assert math.isclose(mech+Q*(npos-nneg),P,abs_tol=1e-14)
        for site,internal in enumerate(x):
            if internal==2 or (x.count(2)==1 and not rung):
                continue
            other=list(x);other[site]=2; other=tuple(other)
            nphot=npos if internal==0 else nneg
            y=states.index(other)
            element=VACUUM[internal]*math.sqrt(nphot)*(1 if x.count(2)==0 else rung)
            h[j,y]=h[y,j]=element
    return states,h


def evolve(h,initial,time):
    e,u=np.linalg.eigh(h)
    return u@(np.exp(-1j*e*time)*u[initial,:].conj())


def get_case(rung):
    labels,h=symmetric(rung,0)
    x,hh=ordinal(rung)
    out={}
    for source in (0,1):
        lit=[int(source==0)*2,int(source==1)*2,0]
        psi=evolve(h,labels.index(tuple(lit)),TAU)
        full=evolve(hh,x.index((source,source)),TAU)
        probabilities=abs(psi)**2
        for k,ns in enumerate(labels):
            matched=sum(abs(y)**2 for z,y in zip(x,full) if (z.count(0),z.count(1),z.count(2))==ns)
            assert math.isclose(matched,probabilities[k],abs_tol=1e-13)
        goal=(2*(source==1),2*(source==0),0)
        got=probabilities[labels.index(goal)]
        hit=probabilities[labels.index((0,0,2))] if rung else 0.
        impulse=sum(prob*((P-Q*(n1-n2))-(P-Q*(lit[0]-lit[1]))) for prob,(n1,n2,d) in zip(probabilities,labels))
        on_to_off=float(probabilities@np.diag(h) - h[labels.index(tuple(lit)),labels.index(tuple(lit))])
        out["from_g"+str(source+1)]={"both_opposite_ports":float(got),"two_aux_quanta":float(hit),
                                     "support_mean_impulse":float(impulse),"on_off_net_work":on_to_off}
    # A real Hamiltonian lets us certify a finite-t signal from its cosine Taylor series.
    if rung == math.sqrt(2):
        small=.4
        dd,g0=labels.index((0,0,2)),labels.index((2,0,0))
        ev=np.linalg.eigvalsh(h); centre=(ev[0]+ev[-1])/2
        local=h-centre*np.eye(len(h))
        norm=(ev[-1]-ev[0])/2
        leading=abs((local@local)[dd,g0])*small**2/2
        remainder=(small*norm)**4/math.factorial(4)
        amplitude_min=max(0,leading-remainder)
        exact=abs(evolve(h,g0,small)[dd])**2
        assert 0 < amplitude_min**2 <= exact
        out["certified_short_time"]={"time":small,"leading_real_amplitude_abs":float(leading),
                                      "cosine_operator_norm_error":float(remainder),
                                      "lower_double_probability":float(amplitude_min**2),"exact":float(exact)}
    out['global_ground_energy_at_fixed_sector'] = float(np.linalg.eigvalsh(hh)[0])
    return out


def evaluate():
    hard=get_case(0)
    full=get_case(math.sqrt(2))
    separated=get_case(1)
    # A real high-energy state persists with exactly the published one-particle apparatus.
    U=1e5
    labels,h=symmetric(math.sqrt(2),U)
    dd=labels.index((0,0,2)); low=[i for i in range(len(h)) if i!=dd]
    A=h[np.ix_(low,low)]
    evals=np.linalg.eigvalsh(A);mu=(evals[0]+evals[-1])/2
    anorm=(evals[-1]-evals[0])/2;v=np.linalg.norm(h[low,dd]);detuning=abs(h[dd,dd]-mu)
    # Here v^* psi(0) = 0 for g1,g1.
    bound=v*(1+TAU*(anorm+v))/detuning
    psi=evolve(h,labels.index((2,0,0)),TAU)
    actual=abs(psi[dd])**2
    target=abs(psi[labels.index((0,2,0))])**2
    assert actual <= bound**2 and abs(target-hard["from_g1"]["both_opposite_ports"]) <= 2*TAU*v*bound
    return {"hard":hard,"bosonic_auxiliary":full,"two_separate_first_rungs":separated,"finite_gapped_second_state":{
        "additional_double_energy":U,"maximum_double_probability_bound":float(bound**2),
        "double_probability_at_2p3":float(actual),
        "opposite_joint_port_probability":float(target),
        "opposite_port_difference_from_hard_bound":float(2*TAU*v*bound)}}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    else:
        assert math.isclose(a,b,abs_tol=2e-12,rel_tol=1e-9),(a,b)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    opt=ap.add_mutually_exclusive_group()
    opt.add_argument("--write",action="store_true")
    opt.add_argument("--check",action="store_true")
    a=ap.parse_args()
    r=evaluate()
    path=HERE/"independent_results.json"
    if a.write:
        path.write_text(json.dumps(r,indent=2)+"\n",encoding="utf8")
    else:
        compare(r,json.loads(path.read_bytes()))
    print("2938 independent shared photons/support, spectator labels and finite blocking checked")
