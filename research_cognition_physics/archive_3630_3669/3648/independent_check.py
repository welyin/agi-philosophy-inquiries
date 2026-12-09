"""Two detuned massive receiver coordinates, timed circular readout and switching energy."""
import os
for key in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"]:
    os.environ[key]="1"

import argparse
import json
from pathlib import Path

import numpy as np


OUT=Path(__file__).with_name("independent_results.json")
FREQ=5.
G=.10
D=np.sqrt(2)*G
OMEGA=np.sqrt(2*G**2+D**2)
TIMES=[np.pi/(2*OMEGA),np.pi/OMEGA]


def formula(phi,d,t):
    omega=np.sqrt(2*G**2+d**2)
    alpha=G*np.sin(omega*t)/omega
    b=G*d*(1-np.cos(omega*t))/omega**2
    cross=2*np.exp(1j*phi)*(alpha+1j*b)**2
    return np.array([2*(alpha**2+b**2),cross.real,cross.imag])


def operators(phi,d,nmax,counter,equal_physical_force):
    freq=np.array([FREQ+d,FREQ-d])
    amp=G*np.array([1.,np.exp(1j*phi)])
    if equal_physical_force:
        amp*=np.sqrt(FREQ/freq)
    # Total excitation parity survives the terms e,0 -> g,-1 and their adjoints.
    basis=[(s,x,y) for s in range(2) for x in range(nmax+1)
           for y in range(nmax+1-x) if (s+x+y)%2==1 and s+x+y<=nmax]
    index={v:i for i,v in enumerate(basis)}
    size=len(basis)
    link=np.zeros((size,size),complex)
    xy=np.zeros_like(link)
    lower_pair=np.zeros_like(link)
    for i,(s,x,y) in enumerate(basis):
        if (s,x+1,y-1) in index:
            xy[index[s,x+1,y-1],i]=np.sqrt((x+1)*y)
        if (s,x-1,y-1) in index:
            lower_pair[index[s,x-1,y-1],i]=np.sqrt(x*y)
        if s==0:
            continue
        for axis,number in enumerate([x,y]):
            for step in ([1,-1] if counter else [1]):
                target=(0,x+step*(axis==0),y+step*(axis==1))
                if target in index:
                    j=index[target]
                    value=amp[axis]*np.sqrt(number+int(step==1))
                    link[j,i]=value
                    link[i,j]=value.conjugate()
    coords=np.array(basis)
    e_m=FREQ*coords[:,0]
    e_x=coords[:,1:3]@freq
    h=link+np.diag(e_m+e_x)
    return index,h,link,xy,lower_pair,e_m,e_x


def read(phi,d,nmax,counter,equal_force,halfwidth):
    idx,h,link,xy,lower_pair,e_m,e_x=operators(phi,d,nmax,counter,equal_force)
    energy,v=np.linalg.eigh(h)
    c=v[idx[1,0,0],:].conj()
    diff=energy[:,None]-energy[None,:]
    rows=[]
    for t in TIMES:
        kernel=np.exp(-1j*t*diff)*np.sinc(diff*halfwidth/np.pi)
        rho=v@((c[:,None]*c.conj()[None,:])*kernel)@v.conj().T
        pops=np.diag(rho).real
        x,y=idx[0,1,0],idx[0,0,1]
        p=pops[x]+pops[y]
        s2,s3=2*rho[y,x].real,2*rho[y,x].imag
        full_s3=2*np.trace(rho@xy).imag
        r=np.sqrt((FREQ-d)/(FREQ+d))
        lz=(r+1/r)*full_s3/2+(r-1/r)*np.trace(rho@lower_pair).imag
        dw=-np.trace(rho@link).real
        matter=pops@e_m-FREQ
        receiver=pops@e_x
        np.testing.assert_allclose(dw,matter+receiver,atol=4e-13)
        np.testing.assert_allclose(np.trace(rho),1,atol=4e-13)
        assert p+1e-10>=np.hypot(s3,s2)
        if not counter and not halfwidth and not equal_force:
            np.testing.assert_allclose([p,s2,s3],formula(phi,d,t),atol=6e-13)
        rows.append(dict(t=t,p_one=p,S2=s2,S3=s3,plus_analyzer=(p+s3)/2,
                         minus_analyzer=(p-s3)/2,all_fock_S3=full_s3,
                         canonical_Lz_equal_mass=lz,release_switch_work=dw,
                         matter_energy_change=matter,receiver_energy_change=receiver,
                         higher_excitation_sectors=1-p-pops[idx[1,0,0]]))
    return rows


def run():
    rotating={}
    models={}
    max_error=0.
    for label,phi in [("real",0.),("plus",np.pi/2),("minus",-np.pi/2)]:
        rotating[label]=read(phi,D,1,False,False,0.)
        minus_d=read(phi,-D,1,False,False,0.)
        for pos,neg in zip(rotating[label],minus_d):
            x=formula(np.pi/2,D,pos["t"])
            np.testing.assert_allclose((pos["S3"]+neg["S3"])/2,x[2]*np.sin(phi),atol=2e-13)
        for width in [0.,.4]:
            a=read(phi,D,7,True,True,width)
            b=read(phi,D,11,True,True,width)
            for arow,brow in zip(a,b):
                max_error=max(max_error,max(abs(arow[k]-brow[k]) for k in arow))
            models[f"{label}_window_{width}"]=b
    assert max_error<2e-10
    for width in [0.,.4]:
        assert models[f"real_window_{width}"][0]["S3"]>.65
        assert models[f"plus_window_{width}"][1]["minus_analyzer"]>.985
    return dict(units="hbar=1, equal physical masses; oscillator energies above bare vacuum",
                mean_frequency=FREQ,balanced_transition_coupling=G,detuning=D,
                times=TIMES,omega=OMEGA,number_conserving_matched_amplitudes=rotating,
                full_linear_displacement_equal_physical_force=models,
                max_observable_cutoff_difference_7_to_11=max_error)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    elif isinstance(a,str):
        assert a==b
    else:
        np.testing.assert_allclose(a,b,rtol=3e-10,atol=3e-11)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=run()
    if parser.parse_args().check:
        compare(result,json.loads(OUT.read_text(encoding="utf-8")))
        print("3648 independent check OK")
    else:
        OUT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
