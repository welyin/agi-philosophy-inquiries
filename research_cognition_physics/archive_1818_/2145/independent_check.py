"""Same physical parent at the middle clock and two genuine children later."""
import argparse, hashlib, json
from math import pi
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
M, G = 8, 2.
N = M*(M+1)


def lattice():
    h = np.zeros((N+2,N+2))
    for x in range(M):
        for r in range(M+1):
            a = x*(M+1)+r
            h[a,a] = 5*r
            if r < M:
                for y in (x,(x-1)%M):
                    b = y*(M+1)+r+1
                    h[a,b] = h[b,a] = -1
    for p,r in ((N,0),(N+1,M)):
        h[p,p]=5*r
        h[p,r]=h[r,p]=G
    return h


def direct(h, tau, state):
    # Independent scaled Taylor expansion of the evolution.
    small=-1j*h*tau/48
    v=state.astype(complex)
    for _ in range(48):
        term=v.copy()
        total=v.copy()
        for j in range(1,31):
            term=small@term/j
            total+=term
        v=total
    return v


def norm2(v):
    return float(np.vdot(v,v).real)


def compute():
    h=lattice()
    levels, basis=np.linalg.eigh(h)
    def evolve(tau, state):
        result=basis@(np.exp(-1j*levels*tau)*(basis.T@state))
        assert np.max(abs(result-direct(h,tau,state))) < 1e-12
        return result
    one, two=3*pi/(4*G), pi/(2*G)
    mid=evolve(one,np.eye(N+2)[:,1])
    p=np.zeros_like(mid)
    p[N:]=mid[N:]
    q=mid-p
    a,b=evolve(two,p),evolve(two,q)
    here=[0,M]
    phit=norm2(p)
    yes,no=norm2(a[here]),norm2(b[here])
    cross=np.vdot(b[here],a[here])
    silent=norm2((a+b)[here])
    assert abs(silent-yes-no-2*cross.real)<1e-12
    assert abs(norm2(a)+norm2(b)-1)<1e-12
    proj=np.diag([0]*N+[1,1])
    assert abs(np.linalg.norm(h@proj-proj@h,ord=2)-G)<1e-12
    delta=-2*np.vdot(q,h@p).real
    assert abs(delta+2*G*np.vdot(mid[here],mid[N:]).real)<1e-12
    bell=np.array([1,0,0,1.])/2**.5
    test=[np.outer(bell,bell),np.diag([.5,0,0,.5]),np.diag([.5,.5,0,0])]
    assert np.allclose([bell@rho@bell for rho in test],[1,.5,.25])
    result={"physical_dimension_per_sign": N+2,"number_of_parent_flux_backgrounds": 2,
            "first_duration_hbar_over_J0":one,"second_duration_hbar_over_J0":two,
            "middle_parent":phit,"public_yes_then_two_local":yes,"public_no_then_two_local":no,
            "public_unfiltered_two_local":yes+no,"silent_two_local":silent,
            "probability_separation":yes+no-silent,
            "middle_parent_then_any_two":norm2(a[:N]),"two_local_given_parent":yes/phit,
            "cross_real":cross.real,"cross_imag":cross.imag,
            "open_chain_middle_meter_energy_change_J0":delta,
            "ideal_joint_middle_bell_then_local_children":yes,"separable_joint_upper":phit/2,
            "uncorrelated_joint_upper":phit/4,
            "joint_gap_to_separable":yes-phit/2,"finite_copy_bound_at_gd_hbar_0_002":pi*.002/4}
    # In the unsorted charged realization a full loop tags the root sign.
    # A local zero-flux verification at the true parent selects only the valid Bell branch.
    parent_zero=np.zeros_like(mid)
    parent_zero[N]=mid[N]
    q_bell_then_children=norm2(evolve(two,parent_zero)[here])
    result["middle_parent_zero_flux"]=norm2(parent_zero)
    result["middle_parent_full_flux"]=abs(mid[N+1])**2
    result["ideal_joint_middle_bell_then_local_children"]=q_bell_then_children
    result["joint_gap_to_separable"]=q_bell_then_children-phit/2
    assert q_bell_then_children>phit/2
    return {key:(float(format(value,".4g")) if key=="middle_parent_full_flux" else round(float(value),10)) for key,value in result.items()}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    payload=json.dumps(compute(),ensure_ascii=False,sort_keys=True,indent=2)+"\n"
    file=HERE/"independent_results.json"
    if args.check:
        if file.read_text(encoding="utf-8")!=payload:
            raise SystemExit("independent results differ")
    else:
        file.write_text(payload, encoding="utf-8", newline="\n")
    print(hashlib.sha256(payload.encode()).hexdigest()[:12])
