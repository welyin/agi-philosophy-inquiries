"""Finite periodic Maxwell box. Every unordered physical photon Fock state counted once."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
PLUS=np.diag([1.,-1.,0.])/math.sqrt(2)
CROSS=np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,0.]])/math.sqrt(2)


def polarization(v):
    n=v/np.linalg.norm(v,axis=1)[:,None]
    t=np.cross(np.array([0.,0.,1.]),n)
    axial=np.linalg.norm(t,axis=1)<1e-13
    t[axial]=np.array([1.,0.,0.])
    t/=np.linalg.norm(t,axis=1)[:,None]
    return n,t,np.cross(n,t)


def bilinear(a,port,b):
    return np.sum((a@port)*b,axis=1)


def run(M):
    L=2*math.pi*M
    V=L**3
    cutoff=1.18
    # Every admitted oscillator has |n| <= M*cutoff. The vacuum zero mode is fixed separately.
    lim=math.ceil(M*cutoff)
    x=np.arange(-lim,lim+1)
    first=np.stack(np.meshgrid(x,x,x,indexing="ij"),axis=-1).reshape(-1,3)
    second=np.array([0,0,M])-first
    wp=np.linalg.norm(first,axis=1)/M
    wq=np.linalg.norm(second,axis=1)/M
    keep=(wp>0)&(wq>0)&(wp+wq<=cutoff)
    first,second,wp,wq=(v[keep] for v in (first,second,wp,wq))
    energy=wp+wq
    n,a,b=polarization(first)
    n2,c,d=polarization(second)
    measure=wp*wq/(2*V)
    records={}
    first_frequency=math.sqrt(1+4/M**2)
    shell=np.isclose(energy,first_frequency,rtol=0,atol=1e-12)
    cone=np.isclose(energy,1.,rtol=0,atol=1e-12)
    for label,port in (("plus",PLUS),("cross",CROSS)):
        electric=np.zeros_like(wp)
        stress=np.zeros_like(wp)
        for i in (a,b):
            mag_i=np.cross(n,i)
            for j in (c,d):
                e=bilinear(i,port,j)
                magnetic=bilinear(mag_i,port,np.cross(n2,j))
                electric+=measure*e**2
                stress+=measure*(e+magnetic)**2
        helicity_calc=np.zeros_like(wp)
        for sign in (1,-1):
            e1=(a+1j*sign*b)/math.sqrt(2)
            e2=(c-1j*sign*d)/math.sqrt(2)
            helicity_calc+=measure*4*abs(bilinear(e1,port,e2))**2
        assert np.max(abs(stress-helicity_calc))<2e-14/V
        bright=energy[stress>1e-20/V]
        lowest=float(min(bright))
        at_low=np.isclose(energy,lowest,rtol=0,atol=1e-12)
        records[label]=dict(cone_electric=float(np.sum(electric[cone])),
                            cone_stress=float(np.sum(stress[cone])),
                            lowest_first_shell_stress=float(np.sum(stress[shell])),
                            first_bright_energy=lowest,
                            first_bright_weight=float(np.sum(stress[at_low])),
                            window_stress=float(sum(stress[energy<1.08])))
    expected=(M*M-1)/(12*M*V)
    for entry in records.values():
        assert abs(entry["cone_electric"]-expected)<1e-16
        assert entry["cone_stress"]<1e-21/V
    assert abs(records["plus"]["lowest_first_shell_stress"]-8/(M*M*(M*M+4)*V))<1e-16
    assert records["cross"]["lowest_first_shell_stress"]<1e-21/V
    expected_cross=(math.hypot(M/2-1,1)+math.hypot(M/2+1,1))/M
    assert abs(records["cross"]["first_bright_energy"]-expected_cross)<2e-13
    duration=2*math.pi/(first_frequency-1)
    cross_freq=records["cross"]["first_bright_energy"]
    sinc=math.sin((cross_freq-1)*duration/2)/((cross_freq-1)*duration/2)
    return dict(M=M,length=L,volume=V,normalized_K=1.,
                ordered_pair_momenta_in_window=len(energy),
                collinear_ordered_momenta=int(sum(cone)),ports=records,
                erase_first_shell_duration=duration,
                next_shell_cross_fraction_on_cone_drive=sinc*sinc,
                beat_period_between_first_polarization_lines=2*math.pi/(cross_freq-first_frequency))


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=3e-9,abs_tol=1e-17),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=dict(c=1.,hbar=1.,energy_cap=1.18,boxes=[run(m) for m in (4,8,16,32)])
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        compare(result,json.loads(path.read_text(encoding="utf8")))
        print("3551 finite Fock counting, Maxwell helicity cancellation and polarization dwell times passed")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
