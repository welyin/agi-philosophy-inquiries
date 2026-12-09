"""Finite periodic Nambu spectrum, one pair winding and a physical transverse force."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


DIR=Path(__file__).resolve().parent
SRC=json.loads((DIR.parent/"../archive_3387_3421/3417/results.json").read_text(encoding="utf-8"))[-1]["root"]
TH=SRC["angle"]
MASS=SRC["masses"]


def f(x):
    return 2*(math.cos(TH)*np.sin(x)-math.sin(TH)*np.sin(3*x))


def momenta(n,winding):
    # Periodic individual fermions; their relative central momentum has the q/2 offset.
    index=(2*np.arange(n//2)+winding)%n
    points,count=np.unique(np.minimum(index,n-index),return_counts=True)
    return math.pi*points/n,count/(n//2)


class Box:
    def __init__(self,lx,lt,winding,strain):
        q=2*math.pi*winding/lx
        px,wx=momenta(lx,winding)
        py,wy=momenta(lt,0)
        fp,fm=f(px+q/2),f(px-q/2)
        self.a=((fp+fm)/2)[:,None,None]
        self.b=((fp-fm)/2)[:,None,None]
        self.z=math.exp(-2*strain)*f(py)[None,None,:]**2
        self.other=f(py)[None,:,None]**2+self.z
        self.w=wx[:,None,None]*wy[None,:,None]*wy[None,None,:]
        self.normal=[np.sqrt(self.other+m*m+(self.a+self.b)**2)+
                     np.sqrt(self.other+m*m+(self.a-self.b)**2) for m in MASS]
        self.normal_inverses=[1/np.sqrt(self.other+m*m+(self.a+self.b)**2)+
                              1/np.sqrt(self.other+m*m+(self.a-self.b)**2) for m in MASS]

    def observe(self,x,g,all_values=False):
        h=np.sqrt(self.a**2+x)
        gap=1/g
        energy=x/g
        load=0.
        for i,m in enumerate(MASS):
            ep=np.sqrt(self.other+m*m+(h+self.b)**2)
            em=np.sqrt(self.other+m*m+(h-self.b)**2)
            # (1/ep - 1/em)/h avoids a removable 0/0 at a zero of a(px).
            pairkern=.5*((1/ep+1/em)-4*self.b**2/(ep*em*(ep+em)))
            gap-=np.sum(self.w*pairkern)
            if all_values:
                energy-=np.sum(self.w*(ep+em-self.normal[i]))
                load+=np.sum(self.w*self.z*(1/ep+1/em-self.normal_inverses[i]))
        return (energy,load,gap) if all_values else gap

    def minimum(self,g):
        lo,hi=0.,1.
        assert self.observe(lo,g)<0<self.observe(hi,g)
        for _ in range(45):
            mid=(lo+hi)/2
            if self.observe(mid,g)<0: lo=mid
            else: hi=mid
        x=(lo+hi)/2
        e,load,res=self.observe(x,g,True)
        assert abs(res)<1e-12
        return x,e,load


def check_eigenvalues():
    sx=np.array([[0,1],[1,0]],complex)
    sy=np.array([[0,-1j],[1j,0]])
    sz=np.diag([1.,-1.])
    eye=np.eye(4)
    gam=[np.kron(s,sx) for s in (sx,sy,sz)]+[np.kron(np.eye(2),sz)]
    q=2*math.pi/640
    test=[]
    for x,m in ((.07,MASS[0]),(.14,MASS[1])):
        kx,ky,kz=.25,-.72,.21
        fp,fm=f(kx+q/2),f(kx-q/2)
        core=f(ky)*gam[1]+.97*f(kz)*gam[2]+m*gam[3]
        h=np.block([[core+fp*gam[0],math.sqrt(x)*eye],
                    [math.sqrt(x)*eye,-core-fm*gam[0]]])
        r=math.sqrt(((fp+fm)/2)**2+x)
        evals=[math.sqrt(f(ky)**2+(.97*f(kz))**2+m*m+(r+sign*(fp-fm)/2)**2)
               for sign in (-1,1)]
        predicted=np.sort(np.repeat(evals+[-v for v in evals],2))
        test.append(float(max(abs(np.linalg.eigvalsh(h)-predicted))))
    return test


def work(lx,lt,g,strain):
    q=2*math.pi/lx
    zero=Box(lx,lt,0,strain)
    twist=Box(lx,lt,1,strain)
    x0,e0,f0=zero.minimum(g)
    xq,eq,fq=twist.minimum(g)
    _,f_frozen,_=twist.observe(x0,g,True)
    de=eq-e0
    return {"strain":strain,"q":q,"gap_squared_zero_winding":x0,"gap_squared_one_winding":xq,
            "energy_one_minus_zero":de,"holding_load_one_minus_zero":fq-f0,
            "load_over_stored_energy":(fq-f0)/de,
            "load_over_energy_if_only_q_state_gap_is_frozen_at_x0":(f_frozen-f0)/de}


def compute():
    gc=1/(1-Box(256,128,0,0).observe(0.,1.))
    g=1.01*gc
    err=check_eigenvalues()
    assert max(err)<1e-12
    rows=[]
    for lx,lt in ((640,32),(640,64),(1280,64)):
        h=.00002
        row=work(lx,lt,g,0.)
        minus,plus=work(lx,lt,g,-h),work(lx,lt,g,h)
        derivative=(plus["energy_one_minus_zero"]-minus["energy_one_minus_zero"])/(2*h)
        assert abs(derivative/row["holding_load_one_minus_zero"]-1)<5e-6
        row.update({"physical_dimensions":[lx,lt,lt],"load_from_two_reprepared_energies":derivative})
        rows.append(row)
    return {"g_c_reference":gc,"g":g,"chi":1,"periodic_fermion_boundary":True,
            "finite_Nambu_matrix_eigenvalue_residuals":err,"rows":rows}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    elif isinstance(a,bool): assert a==b
    else: assert math.isclose(a,b,rel_tol=5e-7,abs_tol=2e-12)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    data=compute()
    path=DIR/"independent_results.json"
    if cli.parse_args().check:
        compare(data,json.loads(path.read_text(encoding="utf-8")))
        print("3446 periodic pair winding, exact Nambu branches and transverse work verified")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
