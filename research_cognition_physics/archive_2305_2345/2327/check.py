"""One paid quantum, two quadrupole quadratures, finite energy and angular references."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_bytes())


def value(x):
    x=round(float(x),8)
    return x if x else 0.


def close(a,b):
    np.testing.assert_allclose(a,b,atol=2e-12,rtol=0)


def finite_reference(length,phase,guards_both):
    # Store at least one empty end above; the orientation reference also needs a lower guard.
    data=np.zeros(length+1+int(guards_both),dtype=complex)
    n=np.arange(length)
    shape=np.sqrt(2/(length+1))*np.sin(np.pi*(n+1)/(length+1))
    data[n+int(guards_both)]=shape*np.exp(-1j*n*phase)
    close(np.linalg.norm(data),1.)
    up=np.roll(data,1)
    close(np.vdot(data,up),np.exp(1j*phase)*math.cos(math.pi/(length+1)))
    return data


def material():
    # hbar=mu=omega=1. Only total numbers 0,2 are used in the exact transfer.
    level=5
    lower=np.diag(np.sqrt(np.arange(1,level)),1)
    x=np.kron(lower,np.eye(level))
    y=np.kron(np.eye(level),lower)
    r=[(a+a.T)/math.sqrt(2) for a in (x,y)]
    p=[(a-a.T)/(1j*math.sqrt(2)) for a in (x,y)]
    h=x.T@x+y.T@y
    vac=np.eye(level**2)[:,0]
    plus=(x.T@x.T-y.T@y.T)@vac/2
    cross=x.T@y.T@vac
    code=np.array([vac,plus,cross]).T
    close(code.T@code,np.eye(3))
    circ=np.array([(plus+1j*cross)/math.sqrt(2),(plus-1j*cross)/math.sqrt(2)])
    angular=r[0]@p[1]-r[1]@p[0]
    close(angular@circ.T,circ.T@np.diag([2,-2]))
    def components(v):
        return [v[0]@v[0]-v[1]@v[1],2*v[0]@v[1]]
    q=components(r)
    stress=[kin-el for kin,el in zip(components(p),q)]
    for tens,virial in zip(q,stress):
        dd=h@h@tens-2*h@tens@h+tens@h@h
        close(code.T@(-dd/2-virial)@code,0)
    return code,circ,q,stress


def run():
    cfg=read("inputs.json")
    old=read(cfg["original_transfer"])["resonant_contact"]
    assert old["inventory"]==10
    gap=old["resonant_storage_gap"]
    assert read(cfg["old_jaw_contract"])["linear_read_rank"]==5
    n,m=cfg["energy_reference_occupied_levels"],cfg["angle_reference_occupied_levels"]
    e=finite_reference(n,0,False)
    e_paid_back=np.roll(e,1)
    gE=np.vdot(e,e_paid_back).real
    code,circular,qs,stresses=material()
    raw_transition=np.array([code[:,0]@op@code[:,1:] for op in qs])
    close(raw_transition,np.eye(2))
    rows=[]
    for theta in [*cfg["orientation_pair_in_radians"],cfg["holdout_orientation_in_radians"]]:
        a=finite_reference(m,2*theta,True)
        gA=math.cos(math.pi/(m+1))
        # Rotor momentum goes down on the +2 phonon, up on the -2 phonon.
        v0=np.einsum("s,e,a->sea",code[:,0],e_paid_back,a)
        v1=(np.einsum("s,e,a->sea",circular[0],e,np.roll(a,-1))+
            np.einsum("s,e,a->sea",circular[1],e,np.roll(a,1)))/math.sqrt(2)
        close([np.vdot(v0,v0),np.vdot(v1,v1),np.vdot(v0,v1)],[1,1,0])
        matter=(v0+v1).reshape(code.shape[0],-1)/math.sqrt(2)
        rho=matter@matter.conj().T
        projection=np.array([math.cos(2*theta),math.sin(2*theta)])
        amplitude=np.array([np.trace(rho@op).real for op in qs])
        close(amplitude,gE*gA*projection)
        close([np.trace(rho@op).real for op in stresses],-2*amplitude)
        # A pi phase reversal changes only the vibrational signal; same whole reference marginal.
        minus=(v0-v1).reshape(code.shape[0],-1)/math.sqrt(2)
        close(matter.conj().T@matter,minus.conj().T@minus)
        # The two jaw readings, separated by a quarter oscillator period, recover full stress.
        after=(-v1+v0).reshape(code.shape[0],-1)/math.sqrt(2)
        later=after@after.conj().T
        close([np.trace((later-rho)@op).real for op in qs],-2*amplitude)
        rows.append({"angle":value(theta),"quadrupole_mean_t0_in_hbar_over_omega":list(map(value,amplitude)),
            "full_stress_t0_in_paid_gap":list(map(value,-amplitude))})
    # Absolute kinetic energy of 2*hbar*n rotor and its positive matched compensating battery.
    j=np.arange(-5,5)
    kinetic=2*j**2  # unit hbar^2 / rotor inertia
    balance=kinetic.max()-kinetic
    close(kinetic+balance,50)
    # Spectral radius of the adjacent-coherence Hermitian part on eight occupied levels.
    a=np.diag(np.ones(n-1),1)
    close(np.linalg.eigvalsh((a+a.T)/2)[-1],gE)
    tol=(2*cfg["half_width_of_timing_error_in_mechanical_radians"]+
        2*cfg["orientation_error_in_radians"]+cfg["maximum_phase_error_in_radians"])
    return {"round":2327,"paid_gap_in_original_Delta":gap,"omega_in_original_Delta_over_hbar":value(gap/2),
        "quadrupole_transition_matrix_in_hbar_over_omega":raw_transition.round(10).tolist(),
        "stress_transition_matrix_in_paid_gap":[[-1,0],[0,-1]],
        "reference_coherence":value(gE),"direction_reference_coherence":value(gA),
        "joint_energy_and_direction_coherence":value(gE*gA),
        "source_one_quantum_transfer_by_branch":{"I":"one gap paid to the phase reference; mechanical vacuum",
            "S":"one gap paid to the mechanical quadrupole pair; energy reference unchanged"},
        "rotor_and_kinetic_compensation_energy_in_hbar2_over_rotor_inertia":50,
        "directional_results":rows,"maximum_component_error_from_three_given_phase_tolerances":value(tol*gE*gA),
        "single_original_root_delivery_probability":None,"physical_gravity_measurement":False}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    data=(json.dumps(run(),indent=2,allow_nan=False)+"\n").encode()
    path=HERE/"results.json"
    if cli.parse_args().check:
        if data!=path.read_bytes():
            raise SystemExit("2327 result mismatch")
    else:
        with path.open("xb") as fp:
            fp.write(data)
    print("2327",sha256(data).hexdigest()[:12])
