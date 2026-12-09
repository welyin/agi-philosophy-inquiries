"""Neutral Fock spectroscopy and complete frozen-background fermionic source budget."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
ARCH=HERE.parents[1]
ROOT602=ARCH/"archive_585_628/602/joint_quantum_response_matching_results.json"
ROOT645=ARCH/"archive_629_652/645/joint_thermal_background_source_results.json"


def annihilator(bit):
    c=np.zeros((16,16))
    for initial in range(16):
        if initial & (1<<bit):
            c[initial^(1<<bit),initial]=(-1)**((initial% (1<<bit)).bit_count())
    return c


def fock(h,s):
    c=[annihilator(j) for j in range(4)]
    dirac=sum(c[j].T@c[j+2] for j in (0,1))
    pair=c[2].T@c[3].T
    f=2-(h*h+s*s)/6
    yn,ys=abs(.4-.12j),abs(.31+.09j)
    H=(h*yn*(dirac+dirac.T)+s*ys*(pair+pair.T))/np.sqrt(f)
    J=H*s/(6*f)+ys*(pair+pair.T)/np.sqrt(f)
    return H,J,1j*(pair-pair.T)


def spectral(h,j,temperature):
    e,v=np.linalg.eigh(h)
    p=np.exp(-(e-e.min())/temperature)
    p/=p.sum()
    V=v.conj().T@j@v
    lines={}
    for i in range(len(e)):
        for k in range(i+1,len(e)):
            w=e[k]-e[i]
            strength=(p[i]-p[k])*abs(V[i,k])**2
            if w<1e-10 or strength<1e-18:
                continue
            key=round(float(w),12)
            lines[key]=lines.get(key,0)+strength
    return [dict(omega=w,positive_absorption=s,static_susceptibility=2*s/w)
            for w,s in sorted(lines.items())]


def clock(x):
    return np.sqrt(5+4*np.cos(2*np.pi/3+x))/np.sqrt(3)


def frequencies(h,s):
    f=2-(h*h+s*s)/6
    ys,yn=abs(.31+.09j),abs(.4-.12j)
    m=s*ys
    gap=np.hypot(m,2*h*yn)
    return np.array([h*abs(1.2+.3j),h*abs(.5-.1j),h*abs(.2+.07j),(gap-m)/2,(gap+m)/2])/np.sqrt(f)


def run():
    old=json.loads(ROOT602.read_text(encoding="utf8"))["source_matching"]
    mass_ref=json.loads(ROOT645.read_text(encoding="utf8"))["same_spectrum_thermal_stress"]
    h,s=old["frozen_phi"][1],old["frozen_phi"][4]
    beta=old["beta"]
    masses=frequencies(h,s)
    assert np.max(abs(masses-mass_ref["original_masses"]))<2e-12
    signs=np.array([0.,0.,0.,-1.,1.])
    denom=np.hypot(s*abs(.31+.09j),2*h*abs(.4-.12j))
    logmass=s/(6*old["F"])+signs*abs(.31+.09j)/denom
    fermi=1/(1+np.exp(beta*masses))
    variance=np.array(mass_ref["excitation_degeneracy"])*fermi*(1-fermi)
    slopes=np.array([masses,masses*logmass])
    cov=(slopes*variance)@slopes.T
    assert np.max(abs(cov-old["conserved_noise_matrix"]))<2e-12
    H,J,Q=fock(h,s)
    jlines=spectral(H,J,1/beta)
    qlines=spectral(H,Q,1/beta)
    response=sum(r["static_susceptibility"] for r in jlines)
    assert abs(response-old["susceptibility_R_zero"][1][1])<2e-12
    for m in masses[-2:]:
        assert min(abs(line["omega"]-2*m) for line in qlines)<1e-10
    rows=[]
    a=-1/np.sqrt(3)
    for sense in (0,1,-1):
        b=s*sense*a
        slopes_x=a+b*logmass
        def gaps(x):
            return clock(x)*frequencies(h,s*clock(sense*x))
        step=2e-5
        finite=(np.log(gaps(step))-np.log(gaps(-step)))/(2*step)
        assert np.max(abs(finite-slopes_x))<2e-10
        rx=a+b*cov[0,1]/cov[0,0]
        residue=beta*float(np.sum(variance*(masses*(slopes_x-rx))**2))
        reference=beta*b*b*(cov[1,1]-cov[0,1]**2/cov[0,0])
        assert abs(residue-reference)<1e-14
        time=7.
        work=b*b*sum(r["static_susceptibility"]*(1-np.cos(r["omega"]*time)) for r in jlines)
        # All finite-frequency work lies here; the charged blocks commute at all times.
        vals,vecs=np.linalg.eigh(H)
        prob=np.exp(-beta*vals)
        prob/=prob.sum()
        def direct(x):
            h1=clock(x)*fock(h,s*clock(sense*x))[0]
            vals1,vecs1=np.linalg.eigh(h1)
            u=(vecs1*np.exp(-1j*vals1*time))@vecs1.T
            trans=abs(vecs.T@u@vecs)**2
            return float(np.sum((vals[:,None]-vals[None,:])*trans*prob[None,:]))
        dx=.001
        cycle=(direct(dx)+direct(-dx))/(2*dx*dx)
        assert abs(cycle-work)<3e-8
        rows.append(dict(singlet_arm=sense,ds_dx=b,optimal_slope=rx,
                         distinct_gap_fractional_slopes=slopes_x.tolist(),
                         residual_beta_variance=residue,integrated_offdiagonal=b*b*response,
                         cycle_work_over_x_squared=work,finite_symmetric_work_over_x_squared=cycle,
                         physical_light_to_heavy_ratio_at_plus_0p03=gaps(.03)[3]/gaps(.03)[4]))
    return dict(neutral_masses=masses[-2:].tolist(),matter_source_absorption=jlines,
                neutral_phase_receiver_absorption=qlines,conserved_covariance=cov.tolist(),rows=rows)


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-8,abs_tol=2e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    checking=parser.parse_args().check
    rows=run()
    dest=HERE/"independent_results.json"
    if checking:
        assert close(rows,json.loads(dest.read_text(encoding="utf8")))
    else:
        dest.write_text(json.dumps(rows,indent=2)+"\n",encoding="utf8")
    print("3475 independent OK")
