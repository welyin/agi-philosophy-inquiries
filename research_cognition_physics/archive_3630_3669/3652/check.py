"""Microscopic finite-box pump residue and on-shell recoil of two dilute test bands."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
SX=np.array([[0.,1.],[1.,0.]])
SY=np.array([[0.,-1j],[1j,0.]])
SZ=np.diag([1.,-1.])


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf-8"))


def root(fun,a,b):
    fa=fun(a)
    assert fa*fun(b)<=0
    for _ in range(55):
        mid=(a+b)/2
        if fa*fun(mid)<=0:
            b=mid
        else:
            a=mid; fa=fun(mid)
    return (a+b)/2


class Band:
    def __init__(self,theta):
        self.c=np.cos(theta); self.s=np.sin(theta)
    def f(self,k):
        return 2*(self.c*np.sin(k)-self.s*np.sin(3*k))
    def velocity(self,k):
        return 2*(self.c*np.cos(k)-3*self.s*np.cos(3*k))
    def energy(self,m,p,kx=0.):
        return np.sqrt(m*m+self.f(p)**2+self.f(kx)**2)


def pump(L,h,b,n0,j,masses):
    step=2*np.pi/L; q=h*step
    # Reflection and pi-shift multiplicities are constant in the two transverse sums.
    ft=b.f(step*(np.arange(L//4)+.5))**2
    transverse=ft[:,None,None]+ft[None,:,None]
    z=step*(np.arange(L//2)+.5)
    z0,z1=b.f(z),b.f(z+q)
    e=np.sqrt(transverse+z0**2); ep=np.sqrt(transverse+z1**2)
    den=ep+e; de2=(ep-e)**2
    overlap=np.maximum(0.,1-(transverse+z0*z1)/(e*ep))
    lap=4*np.sin(q/2)**2
    ky=np.mean(((z1-z0)**2-de2)/den)+j*lap/2
    kt=2*j*lap
    def kernels(s):
        inv=1/(den**2-s)
        a=overlap*de2/(2*den)
        b1=2*overlap*den
        return np.mean(a*inv),np.mean(b1*inv),np.mean(a*inv**2),np.mean(b1*inv**2)
    def effective(s):
        iy,chi,_,_=kernels(s)
        return ky-s*iy-n0**2*s/(kt-s*chi)
    bare=ky*kt/n0**2
    s=root(effective,0.,bare*(1+1e-8))
    w=math.sqrt(s)
    iy,chi,diy,dchi=kernels(s)
    slope=iy+s*diy+n0**2*(kt+s*s*dchi)/(kt-s*chi)**2
    zy=1/(2*w*slope)
    d=.0001*s
    numerical=-(effective(s+d)-effective(s-d))/(2*d)
    np.testing.assert_allclose(numerical,slope,rtol=4e-9)
    ap={}
    for label,m in zip(["light","heavy"],masses):
        loss=np.sqrt(m**2+e**2)-np.sqrt(m**2+ep**2)
        lattice_bound=(b.c-3*b.s)**2*4*abs(np.sin(q))*np.sin(step)/(2*np.sqrt(m*m+12*(b.c+b.s)**2))
        assert lattice_bound>w and loss[loss>1e-11].min()>=lattice_bound-1e-12
        ap[label]=dict(min_abs_mismatch=float(np.min(abs(loss-w))),
                       smallest_strict_positive_loss=float(np.min(loss[loss>1e-11])),
                       analytic_lower_bound_any_nonzero_loss=lattice_bound)
    return dict(L=L,harmonic=h,q=q,omega=w,sea_threshold=float(den.min()),K_y=ky,K_theta=kt,
                y_one_quantum_squared=zy,theta_over_y=n0*w/(kt-s*chi),
                period=2*np.pi/w,omega_over_q_squared=w/q**2,
                full_unmodified_AP_grid=ap)


def state(b,m,p,kx):
    h=b.f(p)*SX+b.f(kx)*SY+m*SZ
    return np.linalg.eigh(h)[1][:,1]


def wrap(x):
    return (x+np.pi)%(2*np.pi)-np.pi


def resonance(row,b,m,kx,rel):
    L,q,w=row["L"],row["q"],row["omega"]
    def loss(p):
        return b.energy(m,p,kx)-b.energy(m,p-q,kx)
    p=root(lambda p:loss(p)-w,q/2,q/2+.2*q)
    pf=p-q
    slope=b.f(p)*b.velocity(p)/b.energy(m,p,kx)-b.f(pf)*b.velocity(pf)/b.energy(m,pf,kx)
    source=(b.f(p)+b.f(pf))*SX+2*b.f(kx)*SY+m*SZ
    ui,uf=state(b,m,p,kx),state(b,m,pf,kx)
    spin=abs(np.vdot(uf,source@ui))
    overlap=abs(np.vdot(uf,ui))
    yw=math.sqrt(row["y_one_quantum_squared"]/L**3)
    density=spin*yw/2
    phase=yw*w*row["theta_over_y"]*overlap
    assert density>phase
    tolerance=L*min(p-root(lambda k:loss(k)-(1-rel)*w,q/2,p),
                    root(lambda k:loss(k)-(1+rel)*w,p,q/2+.25*q)-p)
    return dict(p_initial=p,p_final=pf,transverse_k=kx,theta_z=wrap(L*p),offset_from_half_q=p-q/2,
                energy_initial=b.energy(m,p,kx),energy_final=b.energy(m,pf,kx),
                source_vertex_lnN_abs=spin,spin_overlap=overlap,one_quantum_density_matrix=density,
                phase_vertex_abs_bound=phase,full_matrix_modulus_lower=density-phase,
                full_matrix_modulus_upper=density+phase,coherent_half_swap_time_density=np.pi/(2*density),
                density_only_resonant_doublet_probability_at_one_period=np.sin(density*row["period"])**2,
                ratio_doublet_splitting_to_quantum=2*density/w,
                energy_mismatch_per_radian_twist=slope/L,
                seam_phase_radius_for_registered_energy_error=tolerance)


def compute(cfg):
    mat=read(cfg["band"])[-1]["root"]
    b=Band(mat["angle"]); masses=sorted(mat["masses"])
    ref=read(cfg["pump"]); static=read(cfg["sea"]); norm=read(cfg["normalization"])
    rows=[]
    for L,h in cfg["AP_sea_periodic_pump_boxes"]:
        row=pump(L,h,b,norm["n0"],norm["Jn0"],masses)
        if h==1:
            old=next(v for v in ref["rows"] if v["length"]==L and v["bulk"]==0)
            np.testing.assert_allclose(row["omega"],old["pole"],rtol=3e-10)
            old_stat=next(v for v in static["finite_periodic_boxes"] if v["length"]==L)
            np.testing.assert_allclose(row["K_y"],old_stat["total_kernel"],rtol=2e-13)
        row["axial"]={}
        for label,m in zip(["light","heavy"],masses):
            row["axial"][label]=resonance(row,b,m,0.,cfg["pole_relative_error_target"])
        light=row["axial"]["light"]
        p,pf=light["p_initial"],light["p_final"]
        row["heavy_energy_ratio_at_light_setting"]=(b.energy(masses[1],p)-b.energy(masses[1],pf))/row["omega"]
        rows.append(row)
    row=rows[-1]; L=row["L"]; step=2*np.pi/L
    # Both carrier species receive exactly the same transverse seam phase; only mode indices differ.
    mL,mH=masses
    for n in range(1,L//4):
        def difference(k):
            return mL*mL+b.f(k+n*step)**2-mH*mH-b.f(k)**2
        if difference(-step/2)*difference(step/2)<=0:
            k=root(difference,-step/2,step/2)
            break
    else:
        raise ValueError("No common transverse seam phase")
    lrow=resonance(row,b,mL,k+n*step,cfg["pole_relative_error_target"])
    hrow=resonance(row,b,mH,k,cfg["pole_relative_error_target"])
    np.testing.assert_allclose(lrow["p_initial"],hrow["p_initial"],atol=3e-14)
    np.testing.assert_allclose(lrow["energy_initial"],hrow["energy_initial"],atol=2e-14)
    lo=(lrow["full_matrix_modulus_lower"]/hrow["full_matrix_modulus_upper"])**2
    hi=(lrow["full_matrix_modulus_upper"]/hrow["full_matrix_modulus_lower"])**2
    return dict(masses=masses,soft_pump_constant=ref["ideal_quadratic_coefficient"],
                matter_soft_speed=b.velocity(0.),boxes=rows,
                shared_static_twists=dict(theta_x=L*k,light_x_index=n,heavy_x_index=0,
                theta_z=lrow["theta_z"],light=lrow,heavy=hrow,
                same_energy_strength_ratio_density=(lrow["one_quantum_density_matrix"]/hrow["one_quantum_density_matrix"])**2,
                strength_ratio_bounds_including_phase=[lo,hi]))


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        np.testing.assert_allclose(a,b,rtol=3e-8,atol=1e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    results=compute(read("inputs.json"))
    out=HERE/"results.json"
    if parser.parse_args().check:
        compare(results,json.loads(out.read_text(encoding="utf-8")))
        print("3652 OK")
    else:
        out.write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
