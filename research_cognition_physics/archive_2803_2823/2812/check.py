"""Finite pump plus a pair/hole material test of the chiral Hilbert momentum."""
import argparse
import json
from itertools import combinations
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run():
    cfg=load(HERE/"inputs.json")
    mass,p,ell=cfg["mass"],cfg["momentum"],cfg["helicity"]
    E=np.hypot(p,mass)
    h=np.array([[-ell*p,mass],[mass,ell*p]])
    right=np.diag([0.,1.])
    alpha_r=ell*right
    K=p*right/2+(h@alpha_r+alpha_r@h)/4
    plus_basis=np.full((2,2),.5)
    independent=p*right+ell*mass*(2*plus_basis-np.eye(2))/4
    np.testing.assert_allclose(K,independent)
    evals,U=np.linalg.eigh(h)
    if (U.T@K@U)[0,1]<0:U[:,1]*=-1
    ke=(U.T@K@U)[0,1]
    np.testing.assert_allclose(ke,p*mass/(4*E))
    comm=1j*(h@K-K@h)
    assert np.max(abs(np.diag(U.T@comm@U)))<1e-14
    L=cfg["occupied_pump_levels"]
    Hf=np.diag([0.,2*E]); Hr=2*E*np.diag(np.arange(L+1))
    total=np.kron(Hf,np.eye(L+1))+np.kron(np.eye(2),Hr)
    init=np.zeros((2,L+1),complex);init[0,1:]=1/np.sqrt(L)
    xs,ws=np.polynomial.legendre.leggauss(72)
    ws*=np.exp(-1/(1-xs**2));ws/=ws.sum()
    width=np.pi*cfg["halfwidth_times_E_over_pi"]/E
    centres=np.array(cfg["clock_centres_times_E_over_pi"])*np.pi/E
    visibility=(L-1)/L
    populations=[v["flag"] for v in load(HERE/cfg["old_cargo"])["cases"]]
    rows=[]
    source_value={}
    for sign in (-1,1):
        gate=np.eye(2*(L+1), dtype=complex)
        for j in range(1,L+1):
            pair=[j,L+1+j-1]
            gate[np.ix_(pair,pair)]=np.array([[1,sign*1j],[sign*1j,1]])/np.sqrt(2)
        assert np.max(abs(gate@total-total@gate))<1e-13
        prepared=(gate@init.ravel()).reshape(2,L+1)
        rho=prepared@prepared.conj().T
        np.testing.assert_allclose(np.trace(Hf@rho),E)
        np.testing.assert_allclose(abs(rho[0,1]),visibility/2)
        source_value[sign]=[]
        for t in centres:
            avg=np.zeros((2,2),complex)
            for x,w in zip(xs,ws):
                phase=np.exp(-1j*np.diag(Hf)*(t+x*width))
                avg+=w*(phase[:,None]*rho*phase.conj()[None,:])
            ch=U@avg@U.T
            nr=np.trace(ch@right).real
            ns=np.trace(ch@plus_basis).real
            kr=np.trace(ch@K).real
            for hot in populations:
                mr,ms=[hot+(1-2*hot)*q for q in (nr,ns)]
                known=p*(mr-hot)/(1-2*hot)+ell*mass*(2*(ms-hot)/(1-2*hot)-1)/4
                assert abs(known-kr)<1e-13
                rows.append(dict(sign=sign,centre=t,cargo_population=hot,
                                 right_ticket=mr,plus_ticket=ms,K_before_vacuum_subtraction=kr))
            source_value[sign].append(kr)
    delta=(source_value[1][0]-source_value[-1][0])-(source_value[1][1]-source_value[-1][1])
    bound=4*visibility*ke*np.cos(2*E*width)
    assert delta>=bound>0.4346
    # Real Hermitian parameter basis and the nine allowed flavour preparations.
    flavours=list(np.eye(3,dtype=complex)); B=[np.diag(unit.real) for unit in flavours]
    for j,k in combinations(range(3),2):
        v=np.zeros((3,3),complex); v[j,k]=1
        B.extend((v+v.T,1j*(v-v.T)))
    for j,k in combinations(range(3),2):
        for phase in [1,1j]:
            u=np.zeros(3,complex);u[j]=1/np.sqrt(2);u[k]=phase/np.sqrt(2)
            flavours.append(u)
    design=np.array([[np.vdot(v,b.T@v).real for b in B] for v in flavours])
    singular=np.linalg.svd(design,compute_uv=False)
    assert singular[-1]>.4 and np.linalg.matrix_rank(design)==9
    eps=cfg["receiver_probability_error"]; ep=cfg["cargo_population_error"]
    dn=(eps+ep)/(1-2*(max(populations)+ep))
    allowance=4*(p+mass/2)*dn
    return dict(pair_gap=2*E,offdiagonal=ke,pump_energy_initial=E*(L+1),
                field_energy_gain=E,mean_pump_energy_final=E*L,
                ideal_double_difference=delta,rigorous_double_difference_lower=bound,
                double_read_error_upper=allowance,margin_after_read_errors=bound-allowance,
                nine_flavour_rank=int(np.linalg.matrix_rank(design)),
                smallest_singular_value=singular[-1],
                two_read_source_energy_bounds=[mass,p],tickets=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true");parser.add_argument("--check",action="store_true")
    args=parser.parse_args();res=run(); out=HERE/"results.json"
    if args.write:out.write_text(json.dumps(res,indent=2)+"\n",encoding="utf-8")
    if args.check:
        old=load(out)
        for key in res.keys()-{"tickets"}:
            np.testing.assert_allclose(res[key],old[key],atol=2e-14)
        for a,b in zip(old["tickets"],res["tickets"]):
            for key in a:np.testing.assert_allclose(a[key],b[key],atol=2e-14)
    print("2812 PASS",res["margin_after_read_errors"],res["nine_flavour_rank"])
