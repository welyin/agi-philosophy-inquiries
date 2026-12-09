"""Two finite mobile masses, a periodic scalar interaction, and real kicks."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
MASS=1.
SUPPORT=9.
CELLS=4
REDUCED=MASS*SUPPORT/(MASS+SUPPORT)


def potential(depth,x):
    n=1+depth*np.cos(x)
    # V = (sqrt(n))''/(2 mu sqrt(n)); its calibrated ground energy is zero.
    return (-depth*np.cos(x)/(2*n) -
            depth**2*np.sin(x)**2/(4*n*n))/(2*REDUCED)


def make_system(depth,cutoff):
    j=np.arange(-cutoff,cutoff+1)
    x=2*np.pi*np.arange(2048)/2048
    coeff=np.fft.fft(potential(depth,x))/len(x)
    v=coeff[(j[:,None]-j[None,:])%len(x)].real
    def h(k,p=j):
        return v+np.diag(p*p/(2*MASS)+(k-p)**2/(2*SUPPORT))
    return j,x,h


def response(depth,cutoff):
    j,x,h=make_system(depth,cutoff)
    e0,u0=np.linalg.eigh(h(0))
    psi=u0[:,0]
    wf=np.exp(1j*np.outer(x,j))@psi
    np.testing.assert_allclose(abs(wf)**2,1+depth*np.cos(x),atol=2.e-9)
    fs=1/np.mean(1/(abs(wf)**2))
    second=1/SUPPORT-2*np.sum(abs(u0[:,1:].T@(j*psi))**2/(e0[1:]-e0[0]))/SUPPORT**2
    predicted=(SUPPORT+MASS*fs)/(SUPPORT*(SUPPORT+MASS))
    assert abs(second-predicted)<1.e-10
    k=1/CELLS
    e,u=np.linalg.eigh(h(k))
    c=u.T@psi
    w0=float(np.dot(psi,h(k)@psi)-e0[0])
    assert abs(w0-k*k/(2*SUPPORT))<1.e-11
    rows=[]
    for time in (0,.5,2,4,8,14):
        state=u@(np.exp(-1j*e*time)*c)
        p=float(np.sum(abs(state)**2*j))
        energy=np.vdot(state,h(k)@state).real
        assert abs(energy-e0[0]-w0)<1.e-11
        rows.append(dict(time=time,particle_p=p,support_p=k-p))
    # A global boost has both periodic phases single-valued. The relative
    # sector after the boost is offset by m*v, not held at integer j.
    velocity=1/CELLS
    kt=(MASS+SUPPORT)*velocity
    common_H=h(kt,j+MASS*velocity)
    common=.5*(MASS+SUPPORT)*velocity**2
    assert np.max(abs(common_H-h(0)-common*np.eye(len(j))))<1.e-11
    # Compare all relative Bloch sectors in the four-period physical ring.
    sectors=[np.linalg.eigvalsh(h(k,j+shift/CELLS))[0] for shift in range(CELLS)]
    assert np.argmin(sectors)==0
    return dict(density_contrast=depth,fs=fs,actuator_dynamic_mass=1/second,
                zero_K_relative_sector_gap=e0[1]-e0[0],
                lowest_other_sector_gap=min(sectors[1:])-sectors[0],
                adiabatic_particle_p=float(np.sum(j*abs(u[:,0])**2)),
                finite_sector_mass=k**2/(2*(e[0]-e0[0])),kick_work=w0,
                kick_excess_above_sector_ground=float(e0[0]+w0-e[0]),
                kick_sector_ground_probability=float(c[0]**2),time_rows=rows,
                all_source_boost_work=common,all_source_momentum=kt)


def rounded(v):
    if isinstance(v,list):
        return [rounded(a) for a in v]
    if isinstance(v,dict):
        return {k:rounded(a) for k,a in v.items()}
    return round(float(v),10)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=[rounded(response(a,36)) for a in [0.,.6,.8,.9]]
    for precise,a in zip(result,[0.,.6,.8,.9]):
        coarse=response(a,29)
        assert abs(coarse["actuator_dynamic_mass"]-precise["actuator_dynamic_mass"])<2.e-8
        assert max(abs(x["particle_p"]-y["particle_p"]) for x,y in zip(
            coarse["time_rows"],precise["time_rows"]))<2.e-8
    file=HERE/"independent_results.json"
    if args.check:
        assert result==json.loads(file.read_text(encoding="utf-8"))
        print("3565 independent OK")
    else:
        file.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
