"""A turned real s-p bond, including a finite isolated flywheel and work accounting."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
H=np.array([[0.,1.,0.],[1.,1.,0.],[0.,0.,1.]],complex)
L=np.array([[0.,0.,0.],[0.,0.,-1j],[0.,1j,0.]])
IDENTITY=np.eye(3)
ENERGIES,BASIS=np.linalg.eigh(H)
GROUND=BASIS[:,0]


def evolve(h,psi,t):
    levels,states=np.linalg.eigh(h)
    return states@(np.exp(-1j*t*levels)*(states.conj().T@psi))


def mean(psi,operator):
    return np.vdot(psi,operator@psi).real


def populations(psi):
    p=abs(BASIS.conj().T@psi)**2
    assert abs(np.sum(p)-1)<1e-12
    return p


def forced(omega):
    time=2*math.pi/abs(omega)
    psi=evolve(H-omega*L,GROUND,time)
    p=populations(psi)
    ell=mean(psi,L)
    work=float((ENERGIES-ENERGIES[0])@p)
    assert abs(work-omega*ell)<5e-13
    torque=mean(psi,1j*(H@L-L@H))
    # Independently propagate midpoint Hamiltonians in the laboratory frame.
    check=GROUND.copy()
    steps=2048
    duration=time/steps
    for i in range(steps):
        phi=(i+.5)*duration*omega
        c,s=math.cos(phi),math.sin(phi)
        rotation=np.array([[1.,0.,0.],[0.,c,-s],[0.,s,c]])
        check=rotation@evolve(H,rotation.T@check,duration)
    fidelity=abs(np.vdot(psi,check))**2
    assert 1-fidelity<2e-9
    return dict(angular_speed=omega,duration=time,dark_probability=p[1],
                upper_probability=p[2],internal_angular_momentum=ell,drive_work=work,
                torque_before_stop=torque,midpoint_state_infidelity=max(0.,1-fidelity))


def rotor(inertia,omega,sigma):
    center=int(round(inertia*omega))
    assert abs(center-inertia*omega)<1e-11
    momenta=np.arange(center-20,center+21)
    amplitudes=np.exp(-((momenta-center)/(2*sigma))**2)
    amplitudes/=np.linalg.norm(amplitudes)
    duration=2*math.pi/abs(omega)
    norms=amplitudes**2
    states=[]
    ell=orbital_energy=rotor_gain=0.
    p=np.zeros(3)
    for m,weight in zip(momenta,norms):
        kinetic=(m*IDENTITY-L)@(m*IDENTITY-L)/(2*inertia)
        psi=evolve(H+kinetic,GROUND,duration)
        states.append(psi)
        ell+=weight*mean(psi,L)
        orbital_energy+=weight*(mean(psi,H)-ENERGIES[0])
        rotor_gain+=weight*(mean(psi,kinetic)-mean(GROUND,kinetic))
        p+=weight*populations(psi)
    # e^{i phi} raises the total angular-momentum sector by one.
    z=sum(amplitudes[j+1]*amplitudes[j]*np.vdot(states[j+1],states[j])
          for j in range(len(momenta)-1))
    z0=amplitudes[1:]@amplitudes[:-1]
    assert abs(rotor_gain+orbital_energy)<3e-12
    assert abs(orbital_energy-(ENERGIES-ENERGIES[0])@p)<3e-12
    return dict(inertia=inertia,initial_mean_rotor_speed=omega,sigma_total_m=sigma,norm_edge=norms[0]+norms[-1],
                nominal_time=duration,final_mean_rotor_speed=(center-ell)/inertia,
                material_angular_gain=ell,flywheel_angular_gain=-ell,
                dark_probability=p[1],upper_probability=p[2],material_energy_gain=orbital_energy,
                flywheel_energy_gain=rotor_gain,initial_orientation_contrast=z0,
                final_orientation_contrast=abs(z),orientation_phase_relative_to_nominal=float(np.angle(z)))


def calculate():
    turn=[forced(w) for w in (.2,.8,1.6,-.8)]
    assert abs(turn[1]["drive_work"]-turn[3]["drive_work"])<1e-12
    assert abs(turn[1]["internal_angular_momentum"]+turn[3]["internal_angular_momentum"])<1e-12
    adiabatic=[]
    for w in (.01,.05,.2):
        _,modes=np.linalg.eigh(H-w*L)
        u=modes[:,0]
        adiabatic.append(dict(speed=w,angular_momentum=mean(u,L),inertia_ratio=mean(u,L)/w))
    slow=2*abs(np.vdot(BASIS[:,1],L@GROUND))**2/(ENERGIES[1]-ENERGIES[0])
    return dict(spectrum=ENERGIES.tolist(),dressed_small_speed_inertia=slow,
                adiabatic_turns=adiabatic,rate_steps=turn,
                isolated_flywheel=[rotor(i,w,2.) for i,w in ((25,.8),(100,.8),(25,-.8))])


def compare(found,file):
    if isinstance(found,dict):
        assert found.keys()==file.keys()
        for k in found:
            compare(found[k],file[k])
    elif isinstance(found,list):
        assert len(found)==len(file)
        for a,b in zip(found,file):
            compare(a,b)
    else:
        assert math.isclose(found,file,rel_tol=8e-8,abs_tol=2e-11),(found,file)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    path=HERE/"independent_results.json"
    result=calculate()
    if parser.parse_args().check:
        compare(result,json.loads(path.read_text(encoding="utf8")))
        print("3564 finite turn, laboratory propagation, isolated flywheel and energy verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
