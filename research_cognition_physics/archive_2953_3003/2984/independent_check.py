"""Independent species-ordered Hubbard Hamiltonian and half-filling virtual-winding expansion."""
import argparse
import itertools
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
AREA=2*math.pi/(1+math.sqrt(.96))
PHI=1.8*AREA/math.pi
GAMMA=.04*AREA


def species(n,twist):
    masks=[i for i in range(16) if i.bit_count()==n]
    h=np.zeros((len(masks),len(masks)),complex)
    for j,b in enumerate(masks):
        for a in range(4):
            z=(a+1)%4
            if b&(1<<a) and not b&(1<<z):
                next_mask=b^(1<<a)^(1<<z)
                phase=twist if z==0 else 0.
                sign=(-1)**(n-1) if z==0 else 1
                h[masks.index(next_mask),j]=-sign*np.exp(1j*phase)
    return h+h.conj().T,masks


def model(nup,ndown,phi):
    up,mu=species(nup,phi-GAMMA/2)
    down,md=species(ndown,phi+GAMMA/2)
    hopping=np.kron(up,np.eye(len(md)))+np.kron(np.eye(len(mu)),down)
    double=np.array([(a&b).bit_count() for a,b in itertools.product(mu,md)])
    return hopping,double


def thermals(es,T):
    lower=es[0]
    p=np.exp(-(es-lower)/T)
    return np.array([lower,lower-T*math.log(sum(p)),float(p@es/sum(p))])


def charge_scan(nu,nd,U):
    therm=[]
    for phi in (0.,PHI):
        h,d=model(nu,nd,phi)
        E=np.linalg.eigvalsh(h+U*np.diag(d)) if U is not None else np.linalg.eigvalsh(h[np.ix_(d==0,d==0)])
        if nu==2 and nd==1 and U is None:
            analytic=[]
            for j in range(3):
                angle=-GAMMA/6+2*math.pi*j/3
                one=-2*np.cos((np.arange(4)*2*math.pi+phi+angle)/4)
                analytic.extend(sum(row) for row in itertools.combinations(one,3))
            np.testing.assert_allclose(sorted(analytic),E,atol=3e-13)
        therm.append(thermals(E,.4))
    ground,w,energy=therm[1]-therm[0]
    return dict(ground_work=ground,canonical_work_T04=w,heat_in_T04=energy-w)


def leading(nu,nd):
    pieces=[]
    for phi in (0.,PHI):
        h,d=model(nu,nd,phi)
        low=d==0
        R=1/d[~low]
        hop=h[np.ix_(~low,low)]
        within=h[np.ix_(~low,~low)]
        # Eliminate all one- and two-doublon configurations with their actual energy denominators.
        eff= -hop.conj().T@(R[:,None]*hop)
        e,v=np.linalg.eigh(eff)
        assert e[1]-e[0]>.1
        once=R*(hop@v[:,0])
        twice=np.sqrt(R)*(within@once)
        pieces.append((eff,float(-np.vdot(twice,twice).real),float(e[1]-e[0])))
    np.testing.assert_allclose(pieces[0][0],pieces[1][0],atol=8e-14)
    return pieces[1][1]-pieces[0][1],pieces[0][2]


def compute():
    ans={"phi":PHI,"gamma":GAMMA}
    for nu,nd in ((2,1),(3,1),(2,2),(4,0)):
        row={str(U):charge_scan(nu,nd,U) for U in (None,8,16,32,64,128)}
        if nu+nd==4 and min(nu,nd)>0:
            e4,gap=leading(nu,nd)
            row["winding_coefficient"]=e4
            row["second_order_spin_gap"]=gap
            row["leading_residual"]={str(U):row[str(U)]["ground_work"]-e4/U**3 for U in (16,32,64,128)}
            row["independent_four_body_shift_chi_minus24"]=row["8"]["ground_work"]-row["32"]["ground_work"]
        ans[f"{nu}up_{nd}down"]=row
    return ans


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for key in x: compare(x[key],y[key])
    else:
        np.testing.assert_allclose(x,y,rtol=3e-11,atol=3e-12)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    f=HERE/"independent_results.json"
    result=compute()
    if p.parse_args().check:
        compare(result,json.loads(f.read_text(encoding="utf8")))
        print("2984 spin-species spectra, hole transport and fourth-order winding check OK")
    else:
        f.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
