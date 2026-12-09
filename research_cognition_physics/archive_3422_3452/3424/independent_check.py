"""Finite filled orbitals and site/edge actuators, including nonlinear release."""
import os
for flag in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[flag]="1"
import json
import math
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=json.loads((HERE.parent/"../archive_3387_3421/3417"/"results.json").read_text(encoding="utf8"))[-1]["root"]


def blocks(shape):
    nx,ny,nz=shape
    assert all(n%4==0 for n in shape)
    th=ROOT["angle"]
    def f(k):
        return 2*(np.cos(th)*np.sin(k)-np.sin(th)*np.sin(3*k))
    common=np.zeros((nx,nx))
    for step,amp in ((1,np.cos(th)),(3,np.sin(th))):
        one=np.roll(np.eye(nx),step,axis=1)
        common+=amp*(one+one.T)
    parity=np.diag((-1.)**np.arange(nx))
    hs=[]
    for m in ROOT["masses"]:
        for ky in 2*np.pi*np.arange(ny//2)/ny:
            for kz in 2*np.pi*np.arange(nz//2)/nz:
                a=np.sqrt(m*m+f(ky)**2+f(kz)**2)
                hs.extend([common+a*parity,common-a*parity])
    return np.array(hs),4/(ny*nz)


def filled(hs,amp,profile,weight):
    s=np.sqrt(1+amp*profile)
    ev=np.linalg.eigvalsh(hs*s[None,:,None]*s[None,None,:])
    return weight*np.sum(ev[ev<0])/len(profile)


def oscillators(shape,mode):
    hs,w=blocks(shape)
    n=shape[0]
    q=2*np.pi*mode/n
    profile=np.sqrt(2)*np.cos(q*np.arange(n))
    dy=profile[:,None]-profile[None,:]
    v=(profile[:,None]+profile[None,:])*hs/2
    contact=-hs*dy**2/4
    e,b=np.linalg.eigh(hs)
    neg,pos=b[:,:,:n//2],b[:,:,n//2:]
    c=w/n*np.sum(neg*(contact@neg))
    currents=np.swapaxes(pos,1,2)@v@neg
    gaps=e[:,n//2:,None]-e[:,None,:n//2]
    powers=w/n*currents.ravel()**2
    gap=gaps.ravel()
    selected=powers>1.e-24
    assert powers[~selected].sum()<1.e-18
    unique,pos=np.unique(np.round(gap[selected],11),return_inverse=True)
    strengths=np.bincount(pos,weights=powers[selected])
    g=np.sqrt(2*unique*strengths)
    stiffness=c-sum(g*g/unique**2)
    def diff(h):
        return (filled(hs,h,profile,w)+filled(hs,-h,profile,w)-2*filled(hs,0.,profile,w))/h**2
    fd=(4*diff(.0005)-diff(.001))/3
    assert abs(fd-stiffness)<2.e-6 and stiffness>0
    return q,c,g,unique,stiffness,fd


def pulse_read(c,g,gaps,mass,times):
    a=np.diag(np.r_[c/mass,gaps**2])
    a[0,1:]=a[1:,0]=g/np.sqrt(mass)
    lam,vec=np.linalg.eigh(a)
    assert np.min(lam)>0
    omg=np.sqrt(lam)
    w=vec[0]**2
    rows=[]
    for t in times:
        x=vec@(vec[0]*np.sin(omg*t)/omg)/np.sqrt(mass)
        v=vec@(vec[0]*np.cos(omg*t))/np.sqrt(mass)
        a=x[0]/np.sqrt(mass)
        kinetic=v[0]**2/2
        bare=(c*a*a+sum(v[1:]**2+(gaps*x[1:])**2))/2
        cross=a*np.dot(g,x[1:])
        assert abs(kinetic+bare+cross-1/(2*mass))<1.e-11
        rows.append({"time":t,"rate_response_per_impulse":a,
                     "bare_support_kinetic_over_impulse_squared":kinetic,
                     "bare_sea_and_contact_over_impulse_squared":bare,
                     "cross_energy_over_impulse_squared":cross})
    return {"effective_bare_mass":mass,"first_frequency":omg[0],"first_weight":w[0],
            "initial_rate_velocity_per_impulse":1/mass,"rows":rows}


def nonlinear(shape,mode,kind,dt,j,time):
    """Exact potential flow for matter plus its time-integrated mechanical force."""
    nx=shape[0]
    hs,weight=blocks(shape)
    q=2*np.pi*mode/nx
    profile=np.sqrt(2)*np.cos(q*np.arange(nx))
    e,vec=np.linalg.eigh(hs)
    u=vec[:,:,:nx//2].astype(complex)
    def div(r):
        return r-np.roll(r,1) if kind=="edge" else r
    def adj(f):
        return f-np.roll(f,-1) if kind=="edge" else f-np.mean(f)
    r=np.zeros(nx)
    v=j*adj(profile)
    initial_energy=np.mean(v*v)/2
    baseline=weight*np.sum(e[:,:nx//2])/nx
    minrate=1.
    for _ in range(round(time/dt)):
        r+=v*dt/2
        n=1+div(r)
        minrate=min(minrate,n.min())
        s=np.sqrt(n)
        h=hs*s[None,:,None]*s[None,None,:]
        energy,orb=np.linalg.eigh(h)
        bt=np.swapaxes(orb,1,2)
        ub=bt@u
        d=(energy[:,:,None]-energy[:,None,:])*dt/2
        rhobar=(ub@np.swapaxes(ub.conj(),1,2))*np.exp(-1j*d)*np.sinc(d/np.pi)
        # diag(H * rho_bar) in the physical x basis, with the row degeneracy.
        diag=np.einsum("nxe,nex->nx",orb,(energy[:,:,None]*rhobar)@bt).real
        force=-weight*diag.sum(axis=0)/n
        v+=dt*adj(force)
        u=orb@(np.exp(-1j*energy*dt)[:,:,None]*ub)
        r+=v*dt/2
    n=1+div(r)
    h=hs*np.sqrt(n[None,:,None]*n[None,None,:])
    energy=weight*(u.conj()*(h@u)).sum().real/nx-baseline
    kinetic=np.mean(v*v)/2
    overlap=np.swapaxes(vec[:,:,nx//2:],1,2)@u
    harmonic=np.sqrt(2)*np.cos(2*q*np.arange(nx))
    return {"clock_amplitude":np.mean((n-1)*profile),
            "generated_second_harmonic":np.mean((n-1)*harmonic),
            "initial_impulse_work":initial_energy,"final_support_kinetic":kinetic,
            "sea_energy_gain":energy,"total_energy_error":kinetic+energy-initial_energy,
            "bare_positive_band_population_per_site":weight*np.sum(abs(overlap)**2)/nx,
            "budget_error":abs(np.mean(n)-1),"minimum_rate":min(minrate,n.min())}


def independent_edge_kicks(shape):
    """Square circulation and the longitudinal fraction of a single edge kick."""
    velocity=np.zeros((3,*shape))
    velocity[0,0,0,0]=velocity[1,1,0,0]=1.
    velocity[0,0,1,0]=velocity[1,0,0,0]=-1.
    rates=sum(v-np.roll(v,1,axis=a) for a,v in enumerate(velocity))
    assert not rates.any()
    qs=np.ix_(*[2*np.pi*np.arange(n)/n for n in shape])
    squares=[(2*np.sin(q/2))**2 for q in qs]
    total=sum(squares)
    longitudinal=float(np.mean(np.divide(squares[0],total,out=np.zeros_like(total),where=total>0)))
    return {"unit_square_circulation_total_kinetic":float(np.sum(velocity**2)/2),
            "max_rate_velocity":float(np.max(abs(rates))),"x_single_edge_visible_energy_fraction":longitudinal,
            "x_single_edge_hidden_energy_fraction":1-longitudinal}


def run():
    rows=[]
    for mode in (1,2):
        q,c,g,gaps,k,fd=oscillators((32,8,8),mode)
        mu=1.
        qhat=2*np.sin(q/2)
        info={"m":mode,"q":q,"static_stiffness":k,"filled_energy_second_difference":fd,
              "clamped_contact":c,"first_active_pair_gap":gaps[0],"pair_gap_groups":len(gaps)}
        for name,mass in (("site",mu),("edge",mu/qhat**2)):
            info[name]=pulse_read(c,g,gaps,mass,[12.,24.,40.,76.])
        rows.append(info)
    small={}
    q,c,g,gaps,k,fd=oscillators((16,4,4),1)
    impulse=.003
    time=20.
    for name,mass in (("site",1.),("edge",1/(2*np.sin(q/2))**2)):
        coarse=nonlinear((16,4,4),1,name,.05,impulse,time)
        fine=nonlinear((16,4,4),1,name,.025,impulse,time)
        half=nonlinear((16,4,4),1,name,.025,impulse/2,time)
        assert abs(fine["clock_amplitude"]-coarse["clock_amplitude"])<3.e-6
        assert fine["budget_error"]<1.e-12 and abs(fine["total_energy_error"])<5.e-9
        linear=pulse_read(c,g,gaps,mass,[time])["rows"][0]["rate_response_per_impulse"]
        small[name]={"finite_impulse":impulse,"time":time,"dt_0.025":fine,"dt_0.05":coarse,
                     "half_impulse":half,"linear_normalized_amplitude":linear}
    return {"shape":[32,8,8],"bare_site_and_link_inertia":1.,
            "independent_unbalanced_edge_port":independent_edge_kicks((32,8,8)),
            "real_space_oscillators":rows,"finite_amplitude_released_16_4_4":small}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=2.e-7,abs_tol=3.e-10),(a,b)


if __name__=="__main__":
    out=run()
    path=HERE/"independent_results.json"
    if "--check" in sys.argv:
        compare(out,json.loads(path.read_text(encoding="utf8")))
        print("3424 independent finite sea, nonlinear real-time support and conserving flux verified.")
    else:
        path.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")
