"""Static clocks and dynamical force in the full relative three-mass model."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"

import argparse
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def gaussian(order,cutoff):
    x,w=np.polynomial.hermite.hermgauss(order)
    z=x*np.sqrt(2.)
    pol=np.ones((order,cutoff+1))
    if cutoff>=1:
        pol[:,1]=z
    for n in range(1,cutoff):
        pol[:,n+1]=(z*pol[:,n]-np.sqrt(n)*pol[:,n-1])/np.sqrt(n+1)
    return z,pol*np.sqrt(w[:,None]/np.sqrt(np.pi))


def potential(X,y,m1,m2,ms,b,gm):
    left=X+m2*y/(m1+m2)
    right=X-m1*y/(m1+m2)
    l2=b*b+left**2
    r2=b*b+right**2
    cross=-gm*(m1/np.sqrt(l2)+m2/np.sqrt(r2))
    derivative=gm*(m1*left/l2**1.5+m2*right/r2**1.5)
    mutual=-gm*m1*m2/ms/np.sqrt(4*b*b+y*y)
    return cross+mutual,derivative


def experiment(cfg,center,gm,cutoff,order):
    m1,m2=cfg["target_masses"]
    ms,b,omega=cfg["source_mass"],cfg["transverse_offset"],cfg["omega"]
    reduced=m1*m2/(m1+m2)
    mx=ms*(m1+m2)/(ms+m1+m2)
    nu,nl=cutoff
    z,by=gaussian(order,nu)
    _,bx=gaussian(order,nl)
    y=z[:,None]/np.sqrt(2*reduced*omega)
    spec_y=np.arange(nu+1)*omega
    def fields(x):
        return potential(x,y,m1,m2,ms,b,gm)
    def diagonals(source_freq):
        xs=center+z/np.sqrt(2*mx*source_freq)
        v,_=fields(xs)
        a=by[:,2]**2@v@bx[:,0]**2
        b1=by[:,0]**2@v@bx[:,1]**2
        return a,b1
    # Calibrate on product-state diagonal energies, without the off-diagonal line.
    source_freq=2*omega
    for _ in range(20):
        va,vb=diagonals(source_freq)
        source_freq=2*omega+va-vb
    va,vb=diagonals(source_freq)
    assert abs(2*omega+va-source_freq-vb)<1e-13
    sx=1/np.sqrt(2*mx*source_freq)
    xs=center+sx*z
    v,dv=fields(xs)
    clock_slope=(by[:,1]**2-by[:,0]**2)@dv
    _,dv_at_center=fields(center)
    point=(((by[:,1]**2-by[:,0]**2)@dv_at_center).item())
    force02=(-by[:,0]*by[:,2])@dv_at_center
    np.testing.assert_allclose(force02.item(),-point/np.sqrt(2),atol=3e-15)
    g_pert=sx*np.dot(bx[:,0]**2,clock_slope)/np.sqrt(2)
    # Independent clamp experiment: dressed 0->1 energies at x+/- step.
    # These eigenvalues do not use a 0->2 matrix element.
    step=cfg["clock_halfstep"]
    def gap_scan(positions):
        vv,_=fields(positions)
        hs=np.einsum("yi,yx,yj->xij",by,vv,by,optimize=True)
        ev=np.linalg.eigvalsh(hs+np.diag(spec_y))
        return ev[:,1]-ev[:,0]
    measured_slope=(gap_scan(xs+step)-gap_scan(xs-step))/(2*step)
    g_meas=sx*np.dot(bx[:,0]**2,measured_slope)/np.sqrt(2)
    even=np.arange(0,nu+1,2)
    active=by[:,even]
    vy=np.einsum("yi,yx,yj->xij",active,v,active,optimize=True)
    vp=np.einsum("xp,xij,xq->ipjq",bx,vy,bx,optimize=True)
    count=len(even)*(nl+1)
    vp=vp.reshape(count,count)
    free=(even[:,None]*omega+np.arange(nl+1)[None,:]*source_freq).ravel()
    a,b1=nl+1,1
    np.testing.assert_allclose(vp[a,b1],g_pert,atol=5e-9)
    h=vp+np.diag(free)
    prep=np.zeros(count,complex)
    prep[a],prep[b1]=1/np.sqrt(2),1j/np.sqrt(2)
    signed_rate=2*np.imag(prep[b1].conjugate()*(h@prep)[b1])
    np.testing.assert_allclose(signed_rate,-g_pert,atol=5e-9)
    en,u=np.linalg.eigh(h)
    weights=u[a,:]**2+u[b1,:]**2
    doublet=np.sort(np.argsort(weights)[-2:])
    t_pred=np.pi/(2*abs(g_meas))
    psi=u@(np.exp(-1j*(en-en[0])*t_pred)*u[a,:])
    pops=abs(psi)**2
    source_energy=np.dot(pops,np.tile(np.arange(nl+1)*source_freq,len(even)))
    internal_energy=np.dot(pops,np.repeat(even*omega,nl+1))
    interaction_energy=np.vdot(psi,vp@psi).real-vp[a,a]
    np.testing.assert_allclose(source_energy+internal_energy+interaction_energy,2*omega,atol=2e-12)
    odd01=((-by[:,0]*by[:,1])@dv_at_center).item()
    assert abs(odd01)<2e-14
    return dict(center=center,GM=gm,source_frequency=source_freq,source_width=sx,
                bare_clock_slope_at_center=point,source_force_02=force02.item(),
                source_force_01=odd01,point_approx_coupling=sx*point/np.sqrt(2),
                averaged_first_order_clock_coupling=g_pert,dressed_scan_prediction=g_meas,
                direct_product_state_coupling=vp[a,b1],signed_initial_receiver_population_rate=signed_rate,
                measured_doublet_gap=en[doublet[1]]-en[doublet[0]],
                doublet_min_target_weight=min(weights[doublet]),
                predicted_exchange_time=t_pred,probability_delivered=pops[b1],
                probability_returned=pops[a],other_probability=1-pops[b1]-pops[a],
                source_energy_gain=source_energy,target_energy_change=internal_energy-2*omega,
                interaction_energy_change=interaction_energy,
                clock_finite_strength_bias=g_meas/g_pert-1)


def si(cfg):
    c=cfg["si"]; mass=c["each_mass_kg"]; mx=2*mass/3; z=c["X0_m"]; b=c["b_m"]
    omega=2*np.pi*c["target_hz"]; source_freq=2*np.pi*c["source_hz"]
    hb=c["h"]/(2*np.pi)
    sx=np.sqrt(hb/(2*mx*source_freq))
    sy=np.sqrt(hb/(mass*omega))
    gm=c["G"]*mass
    phi2=gm*(b*b-2*z*z)/(b*b+z*z)**2.5
    phi3=3*gm*z*(2*z*z-3*b*b)/(b*b+z*z)**3.5
    gr=sx*phi3/(2*np.sqrt(2)*omega)
    return dict(source_width_m=sx,target_width_m=sy,source_induced_clock_shift_Hz=phi2/(4*np.pi*omega),
                source_induced_clock_slope_Hz_per_m=phi3/(4*np.pi*omega),
                exchange_angular_frequency_per_second=gr,
                ideal_first_transfer_years=np.pi/(2*abs(gr))/(365.25*86400))


def compute(cfg):
    grids=[]
    for cutoff,order in zip(cfg["target_source_cutoffs"],cfg["gauss_orders"]):
        rows=[experiment(cfg,x,gm,cutoff,order) for gm in cfg["source_GM_samples"] for x in cfg["centers"]]
        grids.append(dict(cutoffs=cutoff,gauss_order=order,rows=rows))
    diff={k:max(abs(a[k]-b[k]) for a,b in zip(grids[0]["rows"],grids[1]["rows"]))
          for k in ["dressed_scan_prediction","measured_doublet_gap","probability_delivered"]}
    assert max(diff.values())<1e-7
    for row in grids[-1]["rows"]:
        assert row["probability_delivered"]>.94
    return dict(grids=grids,grid_max_differences=diff,si_design=si(cfg))


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            if k=="si_design":
                assert a[k].keys()==b[k].keys()
                for name,value in a[k].items():
                    np.testing.assert_allclose(value,b[k][name],rtol=2e-11,atol=0)
            else:
                compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        np.testing.assert_allclose(a,b,rtol=3e-8,atol=4e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    result=compute(cfg)
    out=HERE/"results.json"
    if parser.parse_args().check:
        compare(result,json.loads(out.read_text(encoding="utf-8")))
        print("3649 OK")
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
