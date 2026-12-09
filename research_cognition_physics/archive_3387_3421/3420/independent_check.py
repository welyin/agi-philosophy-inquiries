"""A physical uniaxial displacement, two path lengths, and finite flux work on the same torus."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
ANGLE=.06346488749201
D=.63344563392817
U=((math.sqrt(5)-1)/2,(math.sqrt(5)+1)/2)
ELL=9/8
KAPPA=math.log(2)


def arms(ell,kappa):
    return math.exp(-kappa*(ell-1)),math.exp(-3*kappa*(ell-1))


def bulk(angle,ell,kappa,n=96,torque_only=False):
    ct,st=math.cos(angle),math.sin(angle)
    k=2*np.pi*np.arange(n//4+1)/n
    counts=np.full(len(k),4/n)
    counts[[0,-1]]=2/n
    i,j,l=np.ix_(counts,counts,counts)
    W=i*j*l
    ax,bx=arms(ell,kappa)
    f=[]; g=[]; h=[]
    for axis,(a,b) in enumerate(((ax,bx),(1.,1.),(1.,1.))):
        shape=[1,1,1]
        shape[axis]=-1
        f.append((2*(a*ct*np.sin(k)-b*st*np.sin(3*k))).reshape(shape))
        g.append((2*(a*ct*np.cos(k)-3*b*st*np.cos(3*k))).reshape(shape))
        h.append((-2*(a*st*np.sin(k)+b*ct*np.sin(3*k))).reshape(shape))
    torque=K=0.
    epsilon=np.zeros(3)
    muinv=np.zeros(3)
    for u in U:
        m,dm=u*D*(ct+st),u*D*(ct-st)
        w=m*m+sum(v**2 for v in f)
        e=np.sqrt(w)
        ep=(m*dm+sum(x*y for x,y in zip(f,h)))/e
        torque+=(W*ep).sum()
        if torque_only: continue
        K+=(W*(w+ep**2-dm**2-sum(y**2 for y in h))/e).sum()
        for axis in range(3):
            a,b=(axis+1)%3,(axis+2)%3
            epsilon[axis]+=(W*g[axis]**2*(1-f[axis]**2/w)/(4*w*e)).sum()
            muinv[axis]+=(W*(g[a]*g[b])**2*(1-5*(f[a]*f[b]/w)**2)/(4*w*e)).sum()
    if torque_only: return float(torque)
    lengths=np.array([ell,1.,1.])
    eps_lab=lengths**2*epsilon/ell
    M_lab=ell*muinv/lengths**2
    cm2=4*(lengths*np.array([ax*ct-3*bx*st,ct-3*st,ct-3*st]))**2
    cyx=M_lab[2]/eps_lab[0]
    cyz=M_lab[0]/eps_lab[2]
    cxy=M_lab[2]/eps_lab[1]
    return {"angle":angle,"ell":ell,"physical_torque_per_cell":torque,"K_per_cell":K,
            "matter_squared_speeds_xyz":cm2.tolist(),"physical_electric_xyz":eps_lab.tolist(),
            "physical_magnetic_normal_xyz":M_lab.tolist(),
            "gauge_squared_speeds_x_Ey__y_Ex__y_Ez":[cxy,cyx,cyz],
            "gauge_to_matter_squared_speed_ratios":[cxy/cm2[0],cyx/cm2[1],cyz/cm2[1]],
            "same_y_direction_polarization_ratio_minus_one":cyx/cyz-1}


def equilibrium(ell,kappa):
    lo,hi=-.15,.3
    assert bulk(lo,ell,kappa,torque_only=True)>0>bulk(hi,ell,kappa,torque_only=True)
    for _ in range(45):
        mid=(lo+hi)/2
        if bulk(mid,ell,kappa,torque_only=True)>0: lo=mid
        else: hi=mid
    return (lo+hi)/2


def finite(ell,kappa,p,angle=ANGLE,n=256,nz=64):
    """Added flux is 2*pi*p/n; n x n x nz periodic spatial sites."""
    ct,st=math.cos(angle),math.sin(angle)
    a,b=arms(ell,kappa)
    ky=2*np.pi*np.arange(n)/n
    if p==0:
        fx=2*(a*ct*np.sin(ky)-b*st*np.sin(3*ky))
        fy=2*(ct*np.sin(ky)-st*np.sin(3*ky))
        planar=fx[:,None]**2+fy[None,:]**2
    else:
        flux_number=p+n//2
        groups=math.gcd(flux_number,n)
        s1=np.roll(np.eye(n),1,axis=1)
        s3=np.roll(np.eye(n),3,axis=1)
        horizontal=a*ct*(s1+s1.T)+b*st*(s3+s3.T)
        samples=[]
        for j in range(groups):
            phase=2*np.pi*flux_number*np.arange(n)/n+ky[j]
            diagonal=2*(ct*np.cos(phase)+st*np.cos(3*phase))
            samples.extend(np.linalg.eigvalsh(horizontal+np.diag(diagonal))**2)
        planar=np.array(samples)
    kz=2*np.pi*np.arange(nz)/nz
    z2=(2*(ct*np.sin(kz)-st*np.sin(3*kz)))**2
    return float(-sum(np.sqrt((D*u*(ct+st))**2+planar+zz).mean() for u in U for zz in z2)/nz)


def protocol(kappa):
    grid=[[finite(ell,kappa,p) for p in (0,8,9)] for ell in (1.,ELL)]
    excess=[[row[j]-row[0] for j in (1,2)] for row in grid]
    sA,sB=excess[1][0]-excess[0][0],excess[1][1]-excess[0][1]
    f0,f1=excess[0][1]-excess[0][0],excess[1][1]-excess[1][0]
    assert abs((sA+f1)-(f0+sB))<1e-13
    return {"zero_and_two_flux_energies_per_index_cell":grid,
            "magnetic_excess_per_index_cell":excess,"stretch_work_8_fixed_flux":sA,
            "stretch_work_9_fixed_flux":sB,"flux_work_at_initial_size":f0,"flux_work_at_final_size":f1,
            "mixed_difference":sB-sA,"net_work_after_blank_equal_physical_B_endpoints":sA+f1,
            "bare_zero_flux_stretch_work_per_cell":grid[1][0]-grid[0][0]}


def run():
    original=bulk(ANGLE,1.,KAPPA)
    transport=bulk(ANGLE,ELL,0.)
    clamped=bulk(ANGLE,ELL,KAPPA)
    eq=equilibrium(ELL,KAPPA)
    relaxed=bulk(eq,ELL,KAPPA)
    finer=bulk(eq,ELL,KAPPA,128)
    change=max(abs(x-y) for x,y in zip(relaxed["gauge_to_matter_squared_speed_ratios"],
                                       finer["gauge_to_matter_squared_speed_ratios"]))
    assert change<1e-6
    flat_control=protocol(0.)
    sensitive=protocol(KAPPA)
    assert max(abs(x-1) for x in transport["gauge_to_matter_squared_speed_ratios"])<2e-6
    assert abs(flat_control["mixed_difference"])<1e-13
    assert abs(relaxed["physical_torque_per_cell"])<1e-12 and relaxed["K_per_cell"]>0
    return {"parameters":{"angle_start":ANGLE,"D":D,"stretched_x":ELL,
             "length_decay":KAPPA,"initial_hoppings_to_final_factors":list(arms(ELL,KAPPA)),
             "finite_protocol_box":[256,256,64],"flux_quanta_xy":[2048,2304]},
            "unstrained":original,"index_transported":transport,"sensitive_clamped":clamped,
            "sensitive_rebalanced":relaxed,"maximum_wave_ratio_change_96_to_128_at_relaxed_angle":change,
            "fixed_angle_index_protocol":flat_control,
            "fixed_angle_length_sensitive_protocol":sensitive}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=2e-7,abs_tol=2e-10),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    options=parser.parse_args()
    out=run()
    target=HERE/"independent_results.json"
    if options.check:
        compare(out,json.loads(target.read_text(encoding="utf-8")))
        print("3420 independent --check passed")
    else:
        target.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
