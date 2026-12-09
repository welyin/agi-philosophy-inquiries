"""Autonomous breathing register and a complete, finite band of neutral ring modes."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def exponential(j,q,d):
    scale=math.exp(d*d/2)*math.sqrt(math.factorial(j)*math.factorial(q))
    return scale*sum(d**(j+q-2*i)/(math.factorial(j-i)*math.factorial(q-i)*math.factorial(i))
                     for i in range(min(j,q)+1))


def matrix(band,pairs,shapes,m,length,omega,d):
    labs=sorted((row for row in itertools.product(range(pairs+1),repeat=band+1) if sum(row)<=pairs),
                key=lambda row:(sum(row),row))
    ix={r:i for i,r in enumerate(labs)}
    left,right=(np.zeros((len(labs),len(labs))) for _ in range(2))
    vacuum_slope=0.
    for n in range(band+1):
        k=2*math.pi*n/length
        w=math.hypot(m,k)
        deg=1 if n==0 else 2
        vacuum_slope-=deg*k*k/(2*w)
        for i,row in enumerate(labs):
            N=row[n]
            left[i,i]+=(2*N+deg/2)*(w*w+k*k)/(2*w)
            right[i,i]+=(2*N+deg/2)*m*m/(2*w)
            if sum(row)<pairs:
                col=list(row)
                col[n]+=1
                j=ix[tuple(col)]
                scale=math.sqrt((2*N+1)*(2*N+2)) if n==0 else 2*(N+1)
                f=m*m*scale/(4*w)
                left[j,i]-=f
                left[i,j]-=f
                right[j,i]+=f
                right[i,j]+=f
    plus=np.array([[exponential(j,q,d) for q in range(shapes)] for j in range(shapes)])
    signs=(-1.)**np.arange(shapes)
    minus=plus*np.outer(signs,signs)
    shape=np.diag(omega*(np.arange(shapes)+.5))
    for i in range(shapes-1):
        shape[i,i+1]=shape[i+1,i]=-vacuum_slope*d*math.sqrt(i+1)
    return np.kron(left,minus)+np.kron(right,plus)+np.kron(np.eye(len(labs)),shape),labs,left,right


def run(c,band,pairs,levels,certify,mechanical_calibration=None):
    m,length,d=c["nominal_mass"],c["ring_length"],c["shape_zero_point"]
    n=c["target_mode"]
    k=2*math.pi*n/length
    w=math.hypot(m,k)
    omega=2*w
    duration=math.pi/(2*d*m*m/w)
    if mechanical_calibration is not None:
        omega,d,duration=mechanical_calibration
    H,labels,_,_=matrix(band,pairs,levels,m,length,omega,d)
    energies,v=np.linalg.eigh(H)
    initial=1  # zero material, one shape phonon
    amplitudes=v[initial,:]
    psi=v@(np.exp(-1j*energies*duration)*amplitudes)
    pr=(abs(psi)**2).reshape(len(labels),levels)
    target=tuple(int(i==n) for i in range(band+1))
    j=labels.index(target)
    targetprob=pr[j,0]
    total_phonon=float(np.sum(pr*np.arange(levels)))
    observed_energy=float(np.dot(abs(psi)**2,H.diagonal()))
    coherent_energy=float(np.vdot(psi,H@psi).real)
    assert abs(coherent_energy-H[initial,initial])<1e-10
    assert abs(pr.sum()-1)<2e-12
    out=dict(opposite_pair_and_shape_vacuum=float(targetprob),initial_return=float(pr[0,1]),
             mean_shape_number=total_phonon,unselected_probability=float(1-targetprob-pr[0,1]),
             total_energy=coherent_energy,interaction_coherences_energy=coherent_energy-observed_energy)
    half=v@(np.exp(-.5j*energies*duration)*amplitudes)
    bell_probability=abs(half[initial]+1j*half[j*levels])**2/2
    out["half_time_fixed_phase_bell_fidelity"]=float(bell_probability)
    if mechanical_calibration is None:
        assert bell_probability>.94 and targetprob>.85
    if certify:
        ext=levels+3
        Hout,more,left,right=matrix(band,pairs+1,ext,m,length,omega,d)
        keep=np.array([more.index(l)*ext+q for l in labels for q in range(levels)])
        outside=np.ones(len(Hout),dtype=bool)
        outside[keep]=False
        R=Hout[outside][:,keep]
        obs=(R@v)*amplitudes
        G=obs.T@obs
        kernel=np.sinc(np.subtract.outer(energies,energies)*duration/math.pi)
        avg=float(np.sum(G*kernel))
        assert avg>=0
        ratio=d*math.sqrt(ext+1)/(ext+1-(levels-1))
        tail=math.sqrt(sum(exponential(ext,q,d)**2 for q in range(levels))/(1-ratio**2))
        # Symmetric matrices have operator norm bounded by the largest absolute row sum.
        infinite_tail=tail*(np.linalg.norm(left,np.inf)+np.linalg.norm(right,np.inf))
        bound=duration*(math.sqrt(avg)+infinite_tail)
        out["state_norm_bound_with_analytic_tails"]=float(bound)
        out["finite_residual_rms"]=math.sqrt(avg)
        assert bound < .015
    return out


def compute(c):
    calibr=json.loads((HERE/c["screened_material"]).read_bytes())
    assert c["ring_length"]==calibr["ring"]["length"]
    assert c["nominal_mass"]**2==calibr["synthetic_generator_for_code_verification_only"]["fermion_charge_squared_over_pi"]
    base=run(c,c["physical_band_maximum"],c["pair_cutoffs"][0],c["oscillator_levels"][0],False)
    refined=run(c,c["physical_band_maximum"],c["pair_cutoffs"][1],c["oscillator_levels"][1],True)
    wide=run(c,c["wider_band_maximum"],c["pair_cutoffs"][0],c["oscillator_levels"][0],False)
    assert abs(base["opposite_pair_and_shape_vacuum"]-refined["opposite_pair_and_shape_vacuum"])<.0001
    w=math.hypot(c["nominal_mass"],2*math.pi*c["target_mode"]/c["ring_length"])
    d=c["shape_zero_point"]
    duration=math.pi*w/(2*d*c["nominal_mass"]**2)
    shifts={}
    for mass,length in itertools.product((.990,1.010),(11.988,12.012)):
        shifted=dict(c,nominal_mass=mass,ring_length=length)
        value=run(shifted,c["physical_band_maximum"],3,7,False,(2*w,d,duration))
        shifts[f"{mass:.3f}/{length:.3f}"]=value["opposite_pair_and_shape_vacuum"]
    assert min(shifts.values())>.80
    # Canonical rescaling can switch off the targeted pair element at every s.
    k=2*math.pi*c["target_mode"]/c["ring_length"]
    mass=c["nominal_mass"]
    for s in np.linspace(-.15,.2,9):
        f=.25*math.log(w*w/(k*k+mass**2*math.exp(2*s)))
        pcoef=math.exp(-s-2*f)
        qcoef=(k*k*math.exp(-s)+mass*mass*math.exp(s))*math.exp(2*f)
        assert abs(qcoef-pcoef*w*w)<8e-15
    return dict(calibration_corners_only=shifts,static_force_line_weight=(mass*mass/w)**2,
                omega=w,inertia=1/(4*w*d*d),resonant_pair_matrix_element=d*c["nominal_mass"]**2/w,
                preregistered_time=math.pi*w/(2*d*c["nominal_mass"]**2),
                nominal=base,refined=refined,one_more_spatial_harmonic=wide)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,atol=3e-10,rtol=1e-8)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    group=cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--check",action="store_true")
    group.add_argument("--write",action="store_true")
    args=cli.parse_args()
    data=compute(json.loads((HERE/"inputs.json").read_bytes()))
    output=HERE/"results.json"
    if args.write:
        with output.open("x",encoding="utf8") as f:
            f.write(json.dumps(data,indent=2,allow_nan=False)+"\n")
    else:
        compare(data,json.loads(output.read_bytes()))
        print("3025: autonomous pair conversion, full neutral band, energy and residual bound checked")
