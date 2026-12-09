"""Light bending, radial clock response and fixed-charge stability for a plateau scalar soliton."""
import argparse
import json
from math import asin, isclose, pi, sin, sqrt
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

HERE=Path(__file__).resolve().parent


class Ball:
    def __init__(self,w,order,tail):
        self.w=w
        self.k=sqrt(1-w*w)
        self.r=(pi-asin(w))/w
        self.c=self.r/sin(w*self.r)
        self.end=self.r+tail/self.k
        z,wt=leggauss(order)
        self.x=(z+1)/2
        self.wt=wt/2

    def density(self,r):
        r=np.asarray(r)
        inside=r<=self.r
        f=np.empty_like(r,dtype=float)
        fp=np.empty_like(f)
        x=r[inside]
        wx=self.w*x
        f[inside]=self.c*self.w*np.sinc(wx/pi)
        fp[inside]=self.c*(wx*np.cos(wx)-np.sin(wx))/x**2
        x=r[~inside]
        f[~inside]=self.r*np.exp(-self.k*(x-self.r))/x
        fp[~inside]=-f[~inside]*(self.k+1/x)
        pot=np.where(inside,1.,f*f)
        time=(self.w*f)**2
        grad=fp**2
        return f,fp,time+grad+pot,time+grad-pot,time-grad-pot

    def integ(self,fun,a,b,turns=(),square_at=None):
        total=0.
        if b<=a:
            return total
        limits=[a]+sorted({t for t in (self.r,*turns) if a<t<b})+[b]
        for lo,hi in zip(limits,limits[1:]):
            if lo==square_at:
                x=lo+(hi-lo)*self.x**2
                weight=2*(hi-lo)*self.wt*self.x
            else:
                x=lo+(hi-lo)*self.x
                weight=(hi-lo)*self.wt
            total+=weight@fun(x)
        return float(total)

    def I(self):
        return self.integ(lambda r:4*pi*r*r*self.density(r)[0]**2,0,self.end)

    def mass(self,r):
        return self.integ(lambda x:4*pi*x*x*self.density(x)[2],0,min(r,self.end))

    def active(self,r):
        return self.mass(r)+4*pi*r**3*self.density(np.array([r]))[3][0]

    def lens(self,b):
        def shells(r):
            f,fp,_,_,_=self.density(r)
            c=np.sqrt(np.maximum(0,1-(b/r)**2))
            return 8*pi*r*r*((self.w*f)**2*(1-c)+fp**2*(1-c**3)/3)
        direct=self.integ(shells,0,self.end,(b,),square_at=b)
        # z=b tan(theta), r=b sec(theta). Exterior monopole included to infinity.
        theta0=np.arccos(b/self.r) if b<self.r else -1
        cuts=[0]+([theta0] if theta0>0 else [])+[pi/2]
        geom=0.
        for lo,hi in zip(cuts,cuts[1:]):
            theta=lo+(hi-lo)*self.x
            radii=b/np.cos(theta)
            m=np.array([self.mass(r) for r in radii])
            pr=self.density(radii)[3]
            geom+=(hi-lo)*self.wt@(m*np.cos(theta)+2*pi*b*radii**2*pr)
        assert isclose(direct,geom,rel_tol=5e-10)
        return direct

    def static_checks(self):
        def trace(r):
            _,_,_,pr,pt=self.density(r)
            return 4*pi*r*r*(pr+2*pt)
        assert abs(self.integ(trace,0,self.end))<2e-8

    def hessian(self,ni,no):
        # S-wave u=r*sqrt(4pi)*delta f. Insert the shell exactly at a mesh node.
        full=np.r_[np.linspace(0,self.r,ni+1),np.linspace(self.r,self.end,no+1)[1:]]
        dx=np.diff(full)
        midpoint=(full[1:]+full[:-1])/2
        r=full[1:-1]
        W=(dx[:-1]+dx[1:])/2
        potential=np.where(midpoint<self.r,-self.w**2,self.k**2)
        diag=1/dx[:-1]+1/dx[1:]+(potential[:-1]*dx[:-1]+potential[1:]*dx[1:])/2
        diag[ni-1]-=1/(self.k+1/self.r)
        h=np.diag(diag/W)
        off=-1/(dx[1:-1]*np.sqrt(W[:-1]*W[1:]))
        h+=np.diag(off,1)+np.diag(off,-1)
        f=self.density(r)[0]
        vec=np.sqrt(4*pi*W)*r*f
        raw=np.linalg.eigvalsh(h)
        fixed=np.linalg.eigvalsh(h+4*self.w**2*np.outer(vec,vec)/self.I())
        assert raw[0]<0<raw[1] and fixed[0]>0
        return [float(raw[0]),float(raw[1]),float(fixed[0])]


def evaluate():
    cfg=json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8"))
    assert cfg["scalar_m"]==cfg["field_threshold_v"]==1.
    w=cfg["single_frequency"]; tail=cfg["tail_exponential_lengths"]
    small,large=cfg["radial_quadrature_orders"]
    first=Ball(w,large,tail)
    target=cfg["fused_charge_ratio"]*2*w*first.I()
    lo,hi=cfg["fused_frequency_bracket"]
    for _ in range(48):
        trial=(lo+hi)/2
        if 2*trial*Ball(trial,small,tail).I()>target:
            lo=trial
        else:
            hi=trial
    output={}
    for label,freq in (("single",w),("fused",(lo+hi)/2)):
        b=Ball(freq,large,tail); b.static_checks()
        other=Ball(freq,small,tail)
        q=2*freq*b.I()
        epsilon=0.00001
        q_der=(2*(freq+epsilon)*Ball(freq+epsilon,small,tail).I()-2*(freq-epsilon)*Ball(freq-epsilon,small,tail).I())/(2*epsilon)
        assert q_der<0 and (label=="single" or isclose(q,target,rel_tol=1e-13))
        mass=b.mass(b.end)
        lens={}
        for scale in cfg["impact_parameters_in_single_R"]:
            imp=scale*first.r
            value=b.lens(imp)
            assert isclose(value,other.lens(imp),rel_tol=1e-9)
            lens[str(scale)]={"b_alpha_over_4GM":value/mass,"spherical_energy_fraction":b.mass(imp)/mass,
                              "active_force_fraction":b.active(imp)/mass}
        r1,r2=[s*first.r for s in cfg["clock_radii_in_single_R"]]
        redshift=b.integ(lambda r:np.array([b.active(s) for s in r])/r**2,r1,r2)
        field=b.density(np.array([r1,r2]))[0]
        improve=4*pi*cfg["example_stress_improvement"]*(field[1]**2-field[0]**2)
        meshes=[b.hessian(ni,no) for ni,no in zip(cfg["radial_mesh_counts_inside"],cfg["radial_mesh_counts_outside"])]
        assert max(abs(np.array(meshes[0])-meshes[1]))<0.01
        output[label]={"frequency":freq,"charge":q,"energy":mass,"dQ_domega":q_der,"r_match":b.r,
                       "radial_unconstrained_lowest_two_and_fixed_charge_lowest":meshes[-1],
                       "projected_lens_and_force":lens,"Phi_outer_minus_inner_over_G":redshift,
                       "example_improvement_clock_shift_over_G":improve}
    return output


def compatible(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(compatible(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(compatible(v,w) for v,w in zip(a,b))
    return isclose(a,b,rel_tol=1e-8,abs_tol=1e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=evaluate()
    if args.check:
        assert compatible(result,json.loads((HERE/"independent_results.json").read_text(encoding="utf-8")))
        print("3302 fixed-charge stability, local stress balance, light bending and clock response verified")
    else:
        (HERE/"independent_results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
