"""Trace the same two charges thermally in their ordered-spin boundary channels."""
import argparse
import importlib.util
import itertools
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def read(f):
    return json.loads((HERE/f).read_bytes())


def levels(j,phase):
    one=-2*j*np.cos((2*math.pi*np.arange(4)+phase)/4)
    return np.array([a+b for a,b in itertools.combinations(one,2)])


def therm(e,t):
    f=e.min()-t*math.log(np.exp(-(e-e.min())/t).sum())
    return np.array([f,np.dot(np.exp((f-e)/t),e)])


def sweep(levels_for, phi, temp):
    work, energy = therm(levels_for(phi),temp)-therm(levels_for(0.),temp)
    return np.array([work,energy-work])


def vals(v):
    return dict(work=float(v[0]),heat_into_ring=float(v[1]))


def native_channels(j,phase,angle,temp):
    h=angle/2
    channels=[-h,h,0.,math.pi]
    return np.array([sweep(lambda p:levels(j,p+t),phase,temp) for t in channels])


def finite_sector(j,phi,u,eta):
    one=np.zeros((4,4),complex)
    for n in range(4):
        m=(n+1)%4
        one[m,n]=-j*np.exp(1j*phi/4)
        one[n,m]=one[m,n].conjugate()
    eye=np.eye(4)
    two=np.kron(one,eye)+np.kron(eye,one)
    proj=[]
    for i in range(4):
        if eta==-1 and u is not None:
            column=np.zeros(16)
            column[5*i]=1
            proj.append(column)
            two[5*i,5*i]+=u
        for k in range(i+1,4):
            column=np.zeros(16)
            column[4*i+k]=1/math.sqrt(2)
            column[4*k+i]=-eta/math.sqrt(2)
            proj.append(column)
    p=np.array(proj).T
    return np.linalg.eigvalsh(p.T@two@p)


def weights(state,angle):
    # Boundary maps rightmost spin to the left, after the physical spin transport.
    z=np.exp(-.5j*angle)
    basis=np.array([[1,0,0,0],[0,0,0,1],[0,z,1,0],[0,z,-1,0]],complex).T
    basis[:,2:] /= math.sqrt(2)
    g=np.diag([z,z.conjugate()])
    swap=np.eye(4)[[0,2,1,3]]
    cyclic=np.kron(g,np.eye(2))@swap
    assert np.max(abs(cyclic@basis-basis*np.array([z,z.conjugate(),1,-1])))<1e-12
    w=abs(basis.conj().T@state)**2
    assert abs(sum(w)-1)<1e-12
    return w


def calc(cfg):
    ring=read(cfg["ring"])
    sp=importlib.util.spec_from_file_location("ring2982",HERE/cfg["ring_program"])
    module=importlib.util.module_from_spec(sp)
    sp.loader.exec_module(module)
    sig=[np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1,-1])]
    rot=[math.cos(a/2)*np.eye(2)-1j*math.sin(a/2)*s
         for a,s in zip(read(cfg["spin"])["primitive_angles"],sig)]
    singlet=np.array([0,1,-1,0])/math.sqrt(2)
    words={"x_then_y":rot[2]@rot[1]@rot[0],"y_then_x":rot[2]@rot[0]@rot[1]}
    prepared={k:np.kron(g,np.eye(2))@singlet for k,g in words.items()}
    first=read(cfg["first_ticket"])["rows"]
    result={}
    for temp in ring["temperatures"]:
        scans={}
        for K,lock in itertools.product(ring["curvatures"],["radius","circumference"]):
            old=module.work(ring,K,lock,temp)
            j,phi=old["hopping"],old["phi"]
            angle=K*old["area"]
            sf=sweep(lambda p:levels(j,p+math.pi),phi,temp)
            tr=sweep(lambda p:levels(j,p),phi,temp)
            u=cfg["finite_onsite_U"]
            su=sweep(lambda p:finite_sector(j,p,u,-1),phi,temp)
            tu=sweep(lambda p:finite_sector(j,p,u,1),phi,temp)
            assert np.max(abs(tu-tr))<1e-13
            for eta,twist in [(-1,math.pi),(1,0)]:
                for ph in [0.,phi]:
                    assert np.max(abs(finite_sector(j,ph,None,eta)-np.sort(levels(j,ph+twist))))<1e-12
            channels=native_channels(j,phi,angle,temp)
            rows={}
            for key,state in prepared.items():
                p=weights(state,0.)[-1]
                assert abs(p-first[key]["p_plus"])<1e-12
                native=weights(state,angle)
                compensated=p*sf+(1-p)*tr
                unchanged_spin_input=(weights(singlet,angle)@channels)
                reverse_state=np.kron(words[key].conj().T,np.eye(2))@singlet
                reverse_weights=weights(reverse_state,angle)
                assert abs(weights(reverse_state,0.)[-1]-p)<1e-12
                rows[key]=dict(p_singlet=float(p),native_boundary_probabilities=native.tolist(),
                               compensated=vals(compensated),natural_spin_transport=vals(native@channels),
                               same_active_ticket_inverse_word=vals(reverse_weights@channels),
                               same_singlet_no_rotation=vals(unchanged_spin_input),
                               finite_U_compensated=vals(p*su+(1-p)*tu))
            scans[f"{K}:{lock}"]=dict(phi=phi,native_spin_angle=angle,sector_singlet=vals(sf),sector_triplet=vals(tr),
                     finite_U_singlet=vals(su),words=rows,common_load=old["connected_total_work"]-old["ring_work"])
        result[str(temp)]=scans
    # Worst single endpoint error on the compensated/native orbitals for this menu.
    temp_min=min(ring["temperatures"]); et=ring["max_bath_temperature_error"]
    jmax=1.01
    eH=4*ring["max_hopping_calibration_error"]+(jmax+ring["max_hopping_calibration_error"])*(
        ring["max_loop_phase_error"]+cfg["spinor_twist_angle_error"]/2)+cfg["ring_hamiltonian_residual_norm"]
    eF=eH+math.log(6)*et
    eU=eH+8*jmax*(eH/(temp_min-et)+4*jmax*et/(temp_min*(temp_min-et)))
    tw=cfg["spin_preparation_trace_distance"]+cfg["spinor_twist_angle_error"]/2
    # The exact variation over calibrated channels is directly bounded from the four thermal predictions.
    wspan=qspan=0.
    for temp in ring["temperatures"]:
        for K,lock in itertools.product(ring["curvatures"],["radius","circumference"]):
            old=module.work(ring,K,lock,temp)
            c=native_channels(old["hopping"],old["phi"],K*old["area"],temp)
            wspan=max(wspan,float(np.ptp(c[:,0])))
            qspan=max(qspan,float(np.ptp(c[:,1])))
    width_w=(2*eF+tw*wspan+ring["error_each_flux_work_meter"]+
                ring["other_work_bias_per_sweep"]+ring["auxiliary_work_calibration_error_each"]+
                cfg["finite_contact_work_error_each"])
    width_q=(2*(eU+eF)+tw*qspan+cfg["heat_meter_and_slow_ramp_error_each"]+
             cfg["finite_contact_heat_error_each"])
    feedback={}
    data=result["0.4"][f"{cfg['chosen_holdout_K']}:circumference"]["words"]
    pe=read(cfg["first_ticket"])["one_call_probability_halfwidth"]
    p=first["x_then_y"]["p_plus"]
    for quantity,err in [("work",width_w),("heat_into_ring",width_q)]:
        first_mean=data["x_then_y"]["natural_spin_transport"][quantity]
        second_mean=data["y_then_x"]["natural_spin_transport"][quantity]
        gap=first_mean-second_mean
        covariance=p*(1-p)*gap
        bound=(err+cfg["feedback_route_and_work_sensor_residual_each_condition"])/2+abs(gap)*pe**2
        feedback[quantity]=dict(normal_covariance=covariance,inverted_covariance=-covariance,
                                common_average_at_fair_trigger=(first_mean+second_mean)/2,
                                covariance_halfwidth=bound)
    return dict(scans=result,single_endpoint_energy_error=eH,work_halfwidth=width_w,heat_halfwidth=width_q,
                sector_work_span=wspan,sector_heat_span=qspan,feedback=feedback)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=1e-8,atol=2e-12)


if __name__=="__main__":
    p=argparse.ArgumentParser(); g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--check",action="store_true");g.add_argument("--write",action="store_true")
    args=p.parse_args(); data=calc(read("inputs.json")); path=HERE/"results.json"
    if args.write: path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    else:
        compare(data,read("results.json"))
        subprocess.run([sys.executable,"-B",str(HERE/"thermal_contact.py"),"--check"],check=True)
        print("2983 original ring, two actual spinful carriers, finite repulsion and ordered holonomy checked")

