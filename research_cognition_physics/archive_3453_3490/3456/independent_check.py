"""Finite quantum reference spin and readout noise of an easy-plane two-flavour sea."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

BASE=Path(__file__).resolve().parent


def twist_variance(total_spin,inertia,time):
    # 1-cos(time/I)^(2J-2), computed accurately for a large collective spin.
    fraction=-math.expm1((2*total_spin-2)*math.log1p(-2*math.sin(time/(2*inertia))**2))
    return (1+(total_spin-.5)*fraction)/(2*total_spin)


def explicit_small_irrep():
    total_spin=65
    inertia=64*65*129/(.64*127)
    magnetic=np.arange(-total_spin,total_spin+1)
    jp=np.diag(np.sqrt((total_spin-magnetic[:-1])*(total_spin+magnetic[:-1]+1)),-1)
    jx=(jp+jp.T)/2
    jz=(jp-jp.T)/(2j)
    _,eig=np.linalg.eigh(jx)
    out=[]
    for time in (0.,100.,600.):
        psi=np.exp(-1j*time*magnetic**2/(2*inertia))*eig[:,-1]
        exact=np.linalg.norm(jz@psi)**2/total_spin**2
        predicted=twist_variance(total_spin,inertia,time)
        assert abs(exact-predicted)<2e-13
        out.append(dict(time=time,variance=exact))
    return out


def box(length,angle,spin,exchange,hard,amplitude):
    k=2*np.pi*(np.arange(length)+.5)/length
    f=2*(np.cos(angle)*np.sin(k)-np.sin(angle)*np.sin(3*k))
    x,y,z=np.ix_(f,f,f)
    e=np.sqrt(x*x+y*y+z*z)
    e2=np.roll(e,-1,axis=2)
    overlap=e*e2-x*x-y*y-z*np.roll(z,-1,axis=2)
    q=2*np.pi/length
    lap=4*np.sin(q/2)**2
    kz=exchange*lap+2*np.mean(overlap/(e+e2))
    ky=hard*(1-1/(2*spin))+exchange*lap
    density_spin=spin+1
    omega=math.sqrt(kz*ky)/density_spin
    volume=length**3
    variance=math.sqrt(ky/kz)/(density_spin*volume)
    coherent_work=volume*kz*amplitude**2/4
    total_spin=density_spin*volume
    inertia=spin*total_spin*(2*total_spin-1)/(hard*volume*(2*spin-1))
    selector_energy=4*abs(np.cos(angle)*np.sin(.4)-np.sin(angle)*np.sin(1.2))
    fx=selector_energy/2
    fz=2*(np.cos(angle)*np.sin(q/2)-np.sin(angle)*np.sin(3*q/2))
    initial_vectors=[]
    for position in (1.,-1.):
        hband=np.array([[position*fz,fx],[fx,-position*fz]])
        eb,vb=np.linalg.eigh(hband)
        initial_vectors.append(vb)
    overlap=abs(initial_vectors[0][:,1] @ initial_vectors[1][:,1])
    standing_slope=eb[1]*overlap
    assert abs(standing_slope-fx)<2e-14
    free=[]
    for time in (0.,100.,2*np.pi/omega):
        std=math.sqrt(twist_variance(total_spin,inertia,time))
        free.append(dict(time=time,rms_uniform_nz=std,rms_opposite_frequency_difference=2*selector_energy*std))
    pin=[]
    for hund in (6000.,24000.):
        curvature=np.mean(hund**2*e**2/(2*((hund/2)**2+e**2)**1.5))
        pin.append(dict(hund=hund,uniform_sea_curvature=curvature,
                        approximate_inverse_pinning_frequency=density_spin/math.sqrt(hard*(1-1/(2*spin))*curvature)))
    return dict(length=length,q=q,collective_spin=total_spin,global_projected_inertia=inertia,
                reference_particle_hole_frequency=selector_energy,uniform_rigid_limit=free,
                cosine_mode=dict(stiffness=kz,hard_axis_stiffness=ky,frequency=omega,
                                 single_quantum_matrix_element=math.sqrt(variance),
                                 unperturbed_standing_particle_hole_gap=2*eb[1],
                                 standing_transition_slope_magnitude=standing_slope,
                                 four_line_differential_rms_in_ground_state=4*standing_slope*math.sqrt(variance),
                                 cost_of_coherent_signal=coherent_work,mean_excitation_quanta=coherent_work/omega),
                finite_hund_pinning=pin)


def run():
    mat=json.loads((BASE.parent/"../archive_3387_3421/3417/results.json").read_text(encoding="utf-8"))[-1]["root"]
    return dict(spin=64,hard_axis=.64,ferromagnetic_exchange=.2,coherent_cosine_amplitude=.001,
                working_hund_limit="infinite except for the explicit uniform pinning rows",
                small_collective_spin_explicit=explicit_small_irrep(),
                boxes=[box(n,mat["angle"],64,.2,.64,.001) for n in (16,32,64)])


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for p,q in zip(a,b): compare(p,q)
    elif isinstance(a,str): assert a==b
    else: assert math.isclose(a,b,rel_tol=1e-9,abs_tol=2e-12),(a,b)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=run()
    path=BASE/"independent_results.json"
    if args.check:
        compare(result,json.loads(path.read_text(encoding="utf-8")))
        print("PASS 3456 independent")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
