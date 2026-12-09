"""Equilibrium, isolated radial actuation, and a closed azimuthal turn of a dipole pair."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1., -1.])
ONE = np.eye(2)
XX, YY, XY, YX = [np.kron(a,b) for a,b in ((X,X),(Y,Y),(X,Y),(Y,X))]


def model(cfg, r, phi, signs):
    a,b = signs
    c,s = np.cos(phi), np.sin(phi)
    strength = cfg["dipole_amplitude_at_unit_distance"]/r**3
    exchange = strength*((1-3*c*c)*XX+a*b*(1-3*s*s)*YY-3*c*s*(b*XY+a*YX))
    w1,w2 = cfg["bare_splittings"]
    h = (w1*np.kron(Z,ONE)+w2*np.kron(ONE,Z))/2+exchange
    angular = (a*np.kron(Z,ONE)+b*np.kron(ONE,Z))/2
    return h, -3*exchange/r, angular


def thermal(h, temp):
    e,v = np.linalg.eigh(h)
    weights = np.exp(-(e-min(e))/temp)
    free = min(e)-temp*np.log(weights.sum())
    weights /= weights.sum()
    density = (v*weights)@v.conj().T
    energy = np.dot(e,weights)
    return density, dict(free_energy=free, energy=energy, entropy=(energy-free)/temp)


def avg(rho, operator):
    return np.trace(rho@operator).real


def propagator(h, time):
    e,v=np.linalg.eigh(h)
    return (v*np.exp(-1j*e*time))@v.conj().T


def endpoint(cfg,r,temp,signs):
    h, grad, _ = model(cfg,r,0,signs)
    rho,d = thermal(h,temp)
    d["radial_force_on_arm"]= -avg(rho,grad)
    w1,w2=cfg["bare_splittings"]
    j = cfg["dipole_amplitude_at_unit_distance"]/r**3
    k_even,k_odd=(3,1) if signs[0]==signs[1] else (1,3)
    re=np.hypot((w1+w2)/2,k_even*j)
    ro=np.hypot((w1-w2)/2,k_odd*j)
    np.testing.assert_allclose(np.linalg.eigvalsh(h),np.sort([-re,re,-ro,ro]),atol=3e-15)
    d["even_half_gap"],d["odd_half_gap"]=re,ro
    return d


def heat(cfg, a, b, temp, signs):
    return temp*(endpoint(cfg,b,temp,signs)["entropy"]-endpoint(cfg,a,temp,signs)["entropy"])


def restricted_thermal_contact(cfg,signs,temp):
    h0=model(cfg,cfg["initial_radius"],0,signs)[0]
    h1,grad,_=model(cfg,cfg["final_radius"],0,signs)
    initial,_=thermal(h0,temp)
    heat_total=0.
    force=0.
    even_weights=[]
    for indices in ([0,3],[1,2]):
        block=np.ix_(indices,indices)
        fixed_weight=np.trace(initial[block]).real
        _,a=thermal(h0[block],temp)
        final,b=thermal(h1[block],temp)
        heat_total+=fixed_weight*temp*(b["entropy"]-a["entropy"])
        force-=fixed_weight*avg(final,grad[block])
        if indices[0]==0:
            even_weights=[fixed_weight,np.trace(thermal(h1,temp)[0][block]).real]
    return dict(heat_into_pair=heat_total,final_force=force,
                equilibrium_even_weights_initial_final=even_weights)


def radial_unitary(cfg,signs,steps):
    r0,r1=cfg["initial_radius"],cfg["final_radius"]
    duration=cfg["radial_drive_time"]
    def radius(s):
        return r0+(r1-r0)*s**2*(3-2*s)
    u=np.eye(4,dtype=complex)
    for step in range(steps):
        r=radius((step+.5)/steps)
        u=propagator(model(cfg,r,0,signs)[0],duration/steps)@u
    return u


def angular_turn(cfg,signs,omega,check_numeric=False):
    r=cfg["rotation_radius"]
    temp=cfg["rotation_temperature"]
    h,_,angular=model(cfg,r,0,signs)
    rho,_=thermal(h,temp)
    duration=2*np.pi/abs(omega)
    u=propagator(h-omega*angular,duration)
    final=u@rho@u.conj().T
    work=avg(final-rho,h)
    gain=avg(final-rho,angular)
    np.testing.assert_allclose(work,omega*gain,atol=1e-13)
    if check_numeric:
        # Direct, time-ordered product in the laboratory frame.
        steps=1200
        u_lab=np.eye(4,dtype=complex)
        for k in range(steps):
            angle=omega*duration*(k+.5)/steps
            u_lab=propagator(model(cfg,r,angle,signs)[0],duration/steps)@u_lab
        np.testing.assert_allclose(avg(u_lab@rho@u_lab.conj().T-rho,h),work,atol=8e-5)
    indices=[0,3] if signs[0]==signs[1] else [1,2]
    selected=np.ix_(indices,indices)
    e,v=np.linalg.eigh(h[selected])
    up_chance=abs((v.conj().T@u[selected]@v)[1,0])**2
    p=np.diag(v.conj().T@rho[selected]@v).real
    p_up,p_down=up_chance*p
    np.testing.assert_allclose((e[1]-e[0])*(p_up-p_down),work,atol=2e-14)
    return dict(work_input=work,impulse_on_arm=-gain,active_line=e[1]-e[0],
                upward_work_probability=p_up,downward_work_probability=p_down,
                zero_work_probability=1-p_up-p_down)


def compute(cfg):
    output={}
    r0,r1=cfg["initial_radius"],cfg["final_radius"]
    for name,signs in (("same",[1,1]),("opposite",[1,-1])):
        h0=model(cfg,r0,0,signs)[0]
        h1=model(cfg,r1,0,signs)[0]
        steps=cfg["midpoint_steps"]
        coarse=radial_unitary(cfg,signs,steps//2)
        fine=radial_unitary(cfg,signs,steps)
        cases=[]
        for temp in cfg["temperatures"]:
            a,b=endpoint(cfg,r0,temp,signs),endpoint(cfg,r1,temp,signs)
            rho,_=thermal(h0,temp)
            work_iso=b["free_energy"]-a["free_energy"]
            q=heat(cfg,r0,r1,temp,signs)
            np.testing.assert_allclose(work_iso+q,b["energy"]-a["energy"],atol=1e-13)
            w=avg(fine@rho@fine.conj().T,h1)-avg(rho,h0)
            w0=avg(coarse@rho@coarse.conj().T,h1)-avg(rho,h0)
            assert abs(w-w0)<4e-8 and w>=work_iso-1e-13
            delta_j=cfg["dipole_amplitude_at_unit_distance"]*(r1**-3-r0**-3)
            work_bound=3*np.linalg.norm(h1,ord=2)*cfg["radial_drive_time"]*abs(delta_j)/steps
            fixed=restricted_thermal_contact(cfg,signs,temp)
            assert fixed["heat_into_pair"]<0
            spring=cfg["empty_support_stiffness"]
            natural=cfg["empty_support_natural_radius"]
            storage=spring*((r1-natural)**2-(r0-natural)**2)/2
            j_max=cfg["dipole_amplitude_at_unit_distance"]/r1**3
            minimum_stiffness=spring-36*j_max/r1**2-(9*j_max/r1)**2/temp
            assert minimum_stiffness>0
            cases.append(dict(temperature=temp,initial=a,final=b,isothermal_work=work_iso,
                 isothermal_heat_into_pair=q,isolated_ramp_work=w,coarse_fine_work_difference=abs(w-w0),
                 rigorous_midpoint_work_error_bound=work_bound,parity_preserving_reservoir=fixed,
                 total_reversible_work=work_iso+storage,total_isolated_ramp_work=w+storage,
                 final_external_holding_force=spring*(r1-natural)-b["radial_force_on_arm"],
                 lower_bound_static_total_stiffness=minimum_stiffness,
                 heat_into_pair_if_rethermalized_at_end=b["energy"]-avg(fine@rho@fine.conj().T,h1)))
        turns={}
        for omega in cfg["rotation_speeds"]:
            result=angular_turn(cfg,signs,omega,True)
            mirror=angular_turn(cfg,[-s for s in signs],-omega)
            np.testing.assert_allclose(mirror["work_input"],result["work_input"],atol=2e-14)
            turns[str(omega)] = result
        output[name]=dict(radial_cases=cases,closed_turn=turns)
    low,high=cfg["temperatures"]
    assert heat(cfg,r0,r1,low,[1,-1])>0 and heat(cfg,r0,r1,high,[1,-1])<0
    for _ in range(48):
        mid=(low+high)/2
        if heat(cfg,r0,r1,mid,[1,-1])>0:
            low=mid
        else:
            high=mid
    output["opposite_finite_step_heat_zero_in_bracket"]=(low+high)/2
    return output


def verify_result(actual,saved):
    if isinstance(actual,dict):
        assert actual.keys()==saved.keys()
        for key in actual:
            verify_result(actual[key],saved[key])
    elif isinstance(actual,list):
        assert len(actual)==len(saved)
        for a,b in zip(actual,saved):
            verify_result(a,b)
    else:
        np.testing.assert_allclose(actual,saved,rtol=2e-8,atol=2e-11)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=compute(json.loads((HERE/"inputs.json").read_bytes()))
    target=HERE/"results.json"
    if parser.parse_args().check:
        verify_result(result,json.loads(target.read_bytes()))
        print("3641 OK")
    else:
        target.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
