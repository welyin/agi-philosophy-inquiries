"""A finite, momentum-conserving strain test on the already registered three-port conversion."""
import argparse
import json
from math import pi,sqrt
from pathlib import Path

import numpy as np


G=.06
WAVE=.5
UNIT=.125
MASS=8.
MU=MASS/2
TIME=pi/(sqrt(2)*G)
HERE=Path(__file__).resolve().parent


def step(h,time):
    energies,columns=np.linalg.eigh(h)
    return (columns*np.exp(-1j*energies*time))@columns.conj().T


def h_fixed(q,k):
    directed=G*np.exp(1j*k*q)
    return np.array([[0,G,0],[G,0,directed.conjugate()],[0,directed,0]])


def block(momentum,k,n):
    momenta=np.array([momentum,momentum,momentum+k])
    energies=1.+n/8+momenta**2/(2*MU)
    return np.diag(energies)+h_fixed(0,k)


def tagged_space():
    # |A,p>,|M,p>,|B,p> for each of two momenta, at fixed and opposite counterweight momentum.
    # A closed forward/reverse use during this test reaches only the following connected blocks.
    values=np.arange(-6*UNIT,6*UNIT+.001,UNIT)
    sites=[(i,float(p)) for p in values for i in range(3)]
    def h_variant(w):
        h=np.zeros((len(sites),len(sites)))
        for j,(i,p) in enumerate(sites):
            h[j,j]=1.+2/8+p*p/(2*MU)
            target=(1,p) if i==0 else ((2,p+w) if i==1 else None)
            if target in sites:
                k=sites.index(target)
                h[k,j]=h[j,k]=G
        return h
    idx=sites.index((0,-WAVE/2))
    start=np.zeros(len(sites))
    start[idx]=1.
    hp=h_variant(WAVE)
    hz=h_variant(0.)
    for candidate in (hp,hz):
        assert np.linalg.norm(candidate-candidate.T)<1e-15
    up=step(hp,TIME)
    uz=step(hz,TIME)
    first=up@start
    path=uz@first
    same=up@first
    idle=uz@(uz@start)
    def joint_prob(v,j,p):
        return float(abs(v[sites.index((j,p))])**2)
    # Spectator branch traverses two reference gates, not a zero-energy implicit clock.
    return {"forward_arrival_and_forward_p_shift":joint_prob(first,2,WAVE/2),
            "same_return_initial_p":joint_prob(same,0,-WAVE/2),
            "reference_return_shifted_p":joint_prob(path,0,WAVE/2),
            "full_joint_Bell_return_same_gate_twice":float((1+np.vdot(idle,same).real)/2),
            "full_joint_Bell_return_texture_then_reference":float((1+np.vdot(idle,path).real)/2)}


def evaluate():
    ident=np.eye(3)
    bonds=[]
    for site in (1,2):
        transposition=ident.copy()
        transposition[[0,site]]=transposition[[site,0]]
        bonds.append(transposition/2-ident/4)
    levels,basis=np.linalg.eigh(bonds[0]+bonds[1])
    exchange_difference=basis.T@(bonds[0]-bonds[1])@basis
    central_z=basis.T@np.diag([-.5,.5,.5])@basis
    np.testing.assert_allclose(levels,[-1,0,.5],atol=1e-14)
    np.testing.assert_allclose([abs(exchange_difference[2,0]),abs(central_z[2,0])],
                               [0,sqrt(2)/3],atol=1e-14)
    spectral_width=2*G*WAVE
    fixed=[]
    for q in (0.,1.,4.,pi/WAVE):
        h=h_fixed(q,WAVE)
        dq=1e-5
        force=-(h_fixed(q+dq,WAVE)-h_fixed(q-dq,WAVE))/(2*dq)
        spectrum=np.linalg.eigvalsh(h)
        np.testing.assert_allclose(spectrum,np.linalg.eigvalsh(h_fixed(q,0)),atol=1e-13)
        np.testing.assert_allclose(np.linalg.eigvalsh(force),[-G*WAVE,0,G*WAVE],atol=2e-12)
        fixed.append({"q":q,"signed_force_eigenvalues":np.linalg.eigvalsh(force).tolist(),
                      "arrival":float(abs(step(h,TIME)[2,0])**2)})
    held={}
    for p in (-.5,-.25,-.125,0.,.25):
        assert abs(p/UNIT-round(p/UNIT))<1e-12
        detuning=WAVE*(p+WAVE/2)/MU
        p_final=p+WAVE
        deposits=(p_final**2-p**2)/(2*MASS)
        h=block(p,WAVE,2)
        final=step(h,TIME)[:,0]
        b=float(abs(final[2])**2)
        np.testing.assert_allclose(np.sum(abs(final)**2),1.,atol=1e-13)
        interaction=h_fixed(0,WAVE)
        mean_hop=float(np.vdot(final,interaction@final).real)
        np.testing.assert_allclose(detuning*b+mean_hop,0.,atol=1e-13)
        np.testing.assert_allclose(abs(step(block(p,WAVE,3),TIME)[2,0])**2,b,atol=2e-13)
        held[str(p)]={"loaded_mismatch":detuning,"B_arrival_and_impulse_ticket":b,
                      "mean_mechanical_energy_each":float(deposits*b),
                      "final_contact_energy":mean_hop}
    return {"max_gap_scalar_transition":float(abs(exchange_difference[2,0])),
            "max_gap_central_z_transition":float(abs(central_z[2,0])),
            "box_length":2*pi/UNIT,"support_masses":[MASS,MASS],"pulse_time":TIME,
            "fixed_gate_force_spread":spectral_width,"fixed_position_examples":fixed,
            "finite_momentum_work_points":held,"two_return_routes":tagged_space()}


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for key in x:
            compare(x[key],y[key])
    elif isinstance(x,list) and x and isinstance(x[0],dict):
        for one,two in zip(x,y,strict=True):
            compare(one,two)
    else:
        np.testing.assert_allclose(x,y,atol=3e-11,rtol=3e-11)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=evaluate()
    target=HERE/"independent_results.json"
    if args.write:
        with target.open("w",encoding="utf-8") as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write("\n")
    else:
        compare(result,json.loads(target.read_text(encoding="utf-8")))
        print("3011 independent: clamped spectra, momentum-conserving material exchange, two return ports and energy book verified")
