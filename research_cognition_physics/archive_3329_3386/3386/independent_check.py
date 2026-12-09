"""Fixed-charge thermodynamics and work from an actual six-link face."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
P=json.loads((HERE.parent/"3377"/"inputs.json").read_text(encoding="utf8"))
I=np.eye(2,dtype=complex)
PAULI=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]],complex)
ORDER=(0,1,2,0,1,2)
FERM_STATES=np.array(list(itertools.combinations(range(12),6)))
FILL=np.zeros((len(FERM_STATES),12))
FILL[np.arange(len(FILL))[:,None],FERM_STATES]=1


def material():
    r=np.vstack([np.zeros(3),np.eye(3)])-.25
    f=np.eye(3)
    f[0,1]=P["shear_Fxy"]
    l0=np.linalg.norm(r,axis=1)
    l=np.linalg.norm(r@f.T,axis=1)
    k=P["kappa_reference"]
    w=P["bare_reference_t_beta"]*np.sinh(k*l0)
    ratio=P["contact_amplitude_ratio_A_over_B"]
    site=np.array(P["onsites_reference"])+np.array([ratio,1/ratio])*sum(w*(1/np.tanh(k*l)-1/np.tanh(k*l0)))
    angle=P["spin_angles_at_reference"]*(l/l0)
    rot=np.cos(angle)[:,None,None]*I
    rot[1:]+=1j*np.sin(angle[1:])[:,None,None]*PAULI
    return w/np.sinh(k*l),rot,(site[1]-site[0])/2


W,U,MASS=material()


def ring(phi,scalar=False,arm_factor=1.):
    size=1 if scalar else 2
    b=np.zeros((3*size,3*size),complex)
    for j,l in enumerate(ORDER):
        dst=j//2
        src=((j+1)//2)%3
        phase=np.exp(1j*phi) if j==0 else 1
        strength=W[l]*(arm_factor if j==0 else 1.)
        b[size*dst:size*(dst+1),size*src:size*(src+1)]+=phase*strength*(1 if scalar else U[l])
    return b


def spectrum(b):
    spring=MASS**2*np.eye(len(b))+b.conj().T@b
    h=np.block([[-MASS*np.eye(len(b)),b.conj().T],[b,MASS*np.eye(len(b))]])
    sq,basis=np.linalg.eigh(spring)
    en,states=np.linalg.eigh(h)
    return np.sqrt(sq),basis,en,states,spring,h


def boltzmann(logweight):
    offset=logweight.max()
    scaled=np.exp(logweight-offset)
    return scaled/scaled.sum(),offset+np.log(scaled.sum())


def statistics(spec,temp,canonical=True,angles=256):
    w,_,en,*_=spec
    beta=1/temp
    if canonical:
        energy=FILL@en
        prob,logz=boltzmann(-beta*energy)
        occ=prob@FILL
        uf=prob@energy
        cf=beta**2*prob@((energy-uf)**2)
    else:
        occ=1/(1+np.exp(beta*en))
        logz=np.logaddexp(0,-beta*en).sum()
        uf=occ@en
        cf=beta**2*(en**2)@(occ*(1-occ))
    ferm=dict(free=-temp*logz,u=uf,s=logz+beta*uf,c=cf)
    # +/- charged quanta. The neutral trace is the zero Fourier coefficient.
    theta=np.arange(angles)*2*np.pi/angles if canonical else np.zeros(1)
    x=np.exp(-beta*w+1j*theta[:,None])
    logweight=-beta*w.sum()-2*np.log(abs(1-x)).sum(axis=1)
    prob,logz=boltzmann(logweight)
    logz-=math.log(len(theta))
    n=x/(1-x)
    nr=prob@n.real
    local_e=(1+2*n.real)@w
    ub=prob@local_e
    cb=beta**2*prob@((2*(n*(1+n)).real)@(w*w)+(local_e-ub)**2)
    bos=dict(free=-temp*logz,u=ub,s=logz+beta*ub,c=cb)
    return ferm,bos,occ,nr


def neutral_number_sum(w,temp,limit=160):
    # Positive occupation sums: H[n] is one-sign trace at exactly n quanta.
    h=np.zeros(limit+1)
    g=np.zeros_like(h)
    v=np.zeros_like(h)
    h[0]=1
    for omega in w:
        x=np.exp(-omega/temp)
        for n in range(1,limit+1):
            v[n]+=x*(v[n-1]+2*omega*g[n-1]+omega*omega*h[n-1])
            g[n]+=x*(g[n-1]+omega*h[n-1])
            h[n]+=x*h[n-1]
    z=h@h
    exc=2*(g@h)/z
    cv=(2*(v@h+g@g)/z-exc**2)/temp**2
    first=limit+1
    xmax=np.exp(-2*w.min()/temp)
    term=(1+2*first*w.max())**2*math.comb(first+5,5)**2*xmax**first
    ratio=((first+1)/first*(first+6)/(first+1))**2*xmax
    return w.sum()-temp*np.log(z),w.sum()+exc,cv,term/(1-ratio)


def signed_work(s0,sp,temp,copies,canonical):
    a,b,occ,nr=statistics(s0,temp,canonical)
    p,r,_,_=statistics(sp,temp,canonical)
    fi,ff=a["free"]+copies*b["free"],p["free"]+copies*r["free"]
    ui,uf=a["u"]+copies*b["u"],p["u"]+copies*r["u"]
    heat=temp*(p["s"]-a["s"]+copies*(r["s"]-b["s"]))
    assert abs((uf-ui)-(ff-fi)-heat)<1e-12
    # Both endpoints have Kramers pairs. Within each invariant spin channel
    # the three separated positive frequencies can be followed in order.
    ad=occ@(sp[2]-s0[2])+copies*(1+2*nr)@(sp[0]-s0[0])
    rho=(s0[3]*occ)@s0[3].conj().T
    coord=(s0[1]*((1+2*nr)/(2*s0[0])))@s0[1].conj().T
    sudden=np.trace((sp[5]-s0[5])@rho).real+copies*np.trace((sp[4]-s0[4])@coord).real
    assert ad+1e-11>=ff-fi and sudden+1e-11>=ad
    return dict(free_change=ff-fi,energy_change=uf-ui,isothermal_heat_into_matter=heat,
                c_zero=a["c"]+copies*b["c"],c_pi=p["c"]+copies*r["c"],
                adiabatic_isolated_work=ad,recontact_heat_after_adiabatic=uf-ui-ad,
                irreversible_entropy_produced_on_recontact=(ad-ff+fi)/temp,
                sudden_isolated_work=sudden,recontact_heat_after_sudden=uf-ui-sudden)


def compute():
    wilson=I.copy()
    for j,l in enumerate(ORDER):
        wilson=(U[l] if j%2==0 else U[l].conj().T)@wilson
    theta=np.arccos(np.clip(np.trace(wilson).real/2,-1,1))
    min_separation=np.inf
    points=1025
    for flux in np.linspace(0,np.pi,points):
        # A second bounded control removes a true crossing of the unmodified ring
        # at total spin-resolved flux pi; the original end arm is restored.
        shape=1+.35*np.sin(flux)
        vals=[]
        for sign in [-1,1]:
            bs=ring(flux+sign*theta,True,shape)
            w=np.sqrt(MASS**2+np.linalg.svd(bs,compute_uv=False)**2)
            min_separation=min(min_separation,np.diff(np.sort(w)).min())
            vals.extend(w)
        wa=np.sqrt(MASS**2+np.linalg.svd(ring(flux,False,shape),compute_uv=False)**2)
        np.testing.assert_allclose(np.sort(vals),np.sort(wa),atol=2e-14)
    lower_bound=min_separation-1.7*W[0]*np.pi/(points-1)
    assert lower_bound>0
    s0,sp=spectrum(ring(0)),spectrum(ring(np.pi))
    # Check the rank-zero Fourier integral against an explicitly neutral sum.
    bounds=[]
    for spec in [s0,sp]:
        u=statistics(spec,1.4,True,256)
        v=statistics(spec,1.4,True,512)
        assert max(abs(u[1][k]-v[1][k]) for k in u[1])<2e-12
        f,e,c,tail=neutral_number_sum(spec[0],1.4)
        assert max(abs(f-u[1]["free"]),abs(e-u[1]["u"]),abs(c-u[1]["c"]))<2e-11
        bounds.append(float(tail))
    records={}
    for t in [.17,.35,.7,1.4]:
        records[str(t)]={}
        for n in [1,2]:
            records[str(t)][str(n)]={label:signed_work(s0,sp,t,n,can) for label,can in
                                     [("closed_charges",True),("reservoirs",False)]}
    return dict(onsite_half_difference=MASS,cycle_holonomy_half_trace=np.trace(wilson).real/2,
                w_zero=s0[0].tolist(),w_pi=sp[0].tolist(),
                same_spin_frequency_separation_certified_lower_bound=lower_bound,
                unnormalized_neutral_boson_occupation_tail_bound_worst_temp=max(bounds),
                records=records)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for u,v in zip(a,b):
            compare(u,v)
    else:
        assert math.isclose(a,b,rel_tol=3e-7,abs_tol=3e-10),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    output=compute()
    path=HERE/"independent_results.json"
    if args.check:
        compare(json.loads(path.read_text(encoding="utf8")),output)
        print("3386 independent OK")
    else:
        path.write_text(json.dumps(output,allow_nan=False,indent=2)+"\n",encoding="utf8")
