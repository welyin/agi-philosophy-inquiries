"""Generate joint spin/work relational coherence in two conserved energy blocks."""
import argparse
import json
from pathlib import Path
import numpy as np


HERE=Path(__file__).resolve().parent


def common_pulse(t):
    u=np.eye(12)
    for n in (1,2):
        idx=[3+n,6+n-1]
        u[np.ix_(idx,idx)]=[[np.cos(t),np.sin(t)],[-np.sin(t),np.cos(t)]]
    return u


def minimum_branch_transfer(a,b,target):
    low, high=0.,a*b/(a+b)
    def possible(x):
        return np.sqrt(x*(a-x))+np.sqrt(x*(b-x))
    assert target<=possible(high)+1e-15
    for _ in range(70):
        mid=(low+high)/2
        if possible(mid)<target:
            low=mid
        else:
            high=mid
    return (low+high)/2


def experiment(pa,pb,alpha,angles,frequencies):
    diag=np.kron([1-pa,pa],[1-pb,pb])
    a,b=diag[1:3]
    x=minimum_branch_transfer(a,b,abs(alpha))
    t1=np.arcsin(np.sqrt(x/a))
    t2=-np.arcsin(np.sqrt(x/b))
    z_low=np.kron(np.eye(4),np.diag([-1,1,1]))
    # Conjugation changes the sign of the lower-block rotation only.
    prep = z_low@common_pulse((t2-t1)/2)@z_low@common_pulse((t1+t2)/2)
    # Tune the phase on the A-excited branch if a complex target is requested.
    adjust=np.diag(np.repeat([1,1,-np.exp(-1j*np.angle(alpha)),-np.exp(-1j*np.angle(alpha))],3))
    prep=adjust@prep
    nA=np.repeat([0,0,1,1],3)
    nB=np.repeat([0,1,0,1],3)
    nw=np.tile(np.arange(3),4)
    total=frequencies[0]*nA+frequencies[1]*nB+(frequencies[0]-frequencies[1])*nw
    assert np.max(abs(prep*(total[:,None]-total[None,:])))<1e-10
    np.testing.assert_allclose(prep@prep.conj().T,np.eye(12),atol=1e-14)
    before=np.diag(np.kron(diag,[0.,1.,0.]))
    ready=prep@before@prep.conj().T
    represented=sum(ready[3+n,6+n-1] for n in (1,2))
    np.testing.assert_allclose(represented,alpha,atol=2e-14)
    marginal=np.trace(ready.reshape(4,3,4,3),axis1=1,axis2=3)
    np.testing.assert_allclose(marginal,np.diag(diag),atol=1e-14)
    store=np.diag(np.trace(ready.reshape(4,3,4,3),axis1=0,axis2=2)).real
    np.testing.assert_allclose(store,[x,1-2*x,x],atol=1e-14)
    # Independent endpoint/observer queries. Measure the work level only on a
    # second fixture, or tag a whole energy block while keeping its coherence.
    read_store=ready*(nw[:,None]==nw[None,:])
    read_shell=ready*(total[:,None]==total[None,:])
    rows=[]
    for angle in angles:
        t=np.pi*angle
        v=common_pulse(t)
        p=[float(nB@np.diag(v@rho@v.T).real) for rho in (ready,read_shell,read_store)]
        ordinary=pb+(pa-pb)*np.sin(t)**2
        target=ordinary+alpha.real*np.sin(2*t)
        np.testing.assert_allclose(p,[target,target,ordinary],atol=1e-14)
        rows.append([round(float(y),9) for y in (angle,*p)])
    echo=prep.conj().T@ready@prep
    np.testing.assert_allclose(echo,before,atol=1e-14)
    return {"least_each_side_probability_x":round(x,10),"middle_probability":round(float(store[1]),10),
            "rms_store_excursion_in_gap_units":round(float(np.sqrt(2*x)),10),
            "uniform_pulse_angles_in_radians":np.round([(t1+t2)/2,(t2-t1)/2],10).tolist(),
            "angle_over_pi_B_final_unmarked_or_shell_marked_or_store_marked":rows}


def compute():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    spin=json.loads((HERE/cfg["spin_parameters"]).read_bytes())
    physics=json.loads((HERE/cfg["energy_account"]).read_bytes())
    rows={}
    for name,row in spin["printed_preparation_rows"].items():
        rows[name]=experiment(*row[:2],complex(*row[2:]),cfg["analysis_angles_over_pi"],physics["approximate_larmor_Hz"])
    return rows


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    result=compute()
    if args.check:
        assert result==json.loads((HERE/"results.json").read_bytes())
        print("2197 verified empty-to-relational preparation, sharp work excursion, tagged heat and full coherent return")
    else:
        print(json.dumps(result,indent=2))
