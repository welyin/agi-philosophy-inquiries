"""Finite four-colour closed-number preparation, packet force, and oriented-loop readout."""
import argparse
from itertools import combinations
import json
from math import ceil, comb, log, pi, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def exterior(matrix, subsets):
    return np.array([[np.linalg.det(matrix[np.ix_(a,b)]) if len(a)==len(b) else 0
                      for b in subsets] for a in subsets], dtype=complex)


def validate_arrays(old, new):
    if isinstance(new, dict):
        assert set(old) == set(new)
        for k,v in new.items():
            validate_arrays(old[k],v)
    else:
        np.testing.assert_allclose(old, new, atol=3e-12, rtol=2e-11)


def evaluate(cfg):
    t=cfg['hopping']
    g=cfg['gap_unit']
    axes=np.array(cfg['rail_components'], dtype=float)
    sx=np.array([[0,1],[1,0]],complex)
    sy=np.array([[0,-1j],[1j,0]],complex)
    sz=np.diag([1.,-1.])
    rail=-g*(axes[0]*sx+axes[1]*sy+axes[2]*sz)
    energy,basis=np.linalg.eigh(rail)
    p=float(abs(basis[0,0])**2)
    q=p*(1-p)
    assert abs(q-1/6)<2e-15
    # Actual four-particle ground Slater state among eight orbitals, with all retained b modes included.
    orbitals=np.kron(basis[:,[0]],np.eye(4))
    four=list(combinations(range(8),4))
    coeff=np.array([np.linalg.det(orbitals[list(row),:]) for row in four])
    assert abs(np.vdot(coeff,coeff)-1)<1e-14
    subsets=[s for k in range(5) for s in combinations(range(4),k)]
    numbers=np.array([[int(i in s) for i in range(4)] for s in subsets])
    masses=np.array([sum(abs(c)**2 for c,state in zip(coeff,four)
                         if tuple(i for i in state if i<4)==s) for s in subsets])
    np.testing.assert_allclose(masses, p**numbers.sum(1)*(1-p)**(4-numbers.sum(1)),atol=2e-15)
    omega=np.exp(2j*pi/4)
    fourier=np.array([[omega**(i*j)/2 for j in range(4)] for i in range(4)])
    theta=pi*cfg['source_angle_over_pi']
    port=np.array(cfg['blind_source'])
    simple=np.array(cfg['simple_root'])
    link=fourier@np.diag(np.exp(1j*theta*port/4))@fourier.conj().T
    fibre=exterior(link,subsets)
    shift=np.roll(np.eye(4),1,axis=0)
    walking=np.kron(shift,fibre)
    H=-t*(walking+walking.conj().T)
    plane=np.ones((4,1))/2
    packet=np.kron(plane@plane.T,np.diag(masses))
    charge=numbers@port
    raw=float(np.sum(masses*(-2*t*np.cos(theta*charge/4))))
    np.testing.assert_allclose(np.trace(packet@H),raw,atol=3e-14)
    np.testing.assert_allclose(fibre@fibre.conj().T,np.eye(16),atol=4e-15)
    normalized_P=np.array([0.,1,-1,0])/sqrt(2)
    normalized_Q=np.array([1.,1,1,-3])/sqrt(12)
    simple_P=np.array([1.,1,-1,-1])/2
    simple_Q=np.array([0.,0,1,-1])/sqrt(2)
    def curvatures(source,probe_pair,weights):
        return np.array([np.dot(weights,(numbers@v)**2*np.cos(theta*(numbers@source)/4))
                         for v in probe_pair])
    original=np.array([2 if len(s) in (1,3) else int(len(s)==2) for s in subsets])
    held=curvatures(port,(normalized_P,normalized_Q),masses)/q
    root=curvatures(simple,(simple_P,simple_Q),masses)/q
    np.testing.assert_allclose(held,curvatures(port,(normalized_P,normalized_Q),original)/6,atol=2e-15)
    np.testing.assert_allclose(root[0],root[1],atol=2e-15)
    # Additional non-diagonal SU4 rotation tests the imaginary part with the retained partner.
    loop=np.linalg.matrix_power(link,4)
    origin=np.zeros((8,8),complex)
    origin[:4,:4]=loop
    origin[4:,4:]=np.eye(4)
    path_overlap=np.vdot(coeff,exterior(origin,four)@coeff)
    det=np.linalg.det((1-p)*np.eye(4)+p*loop)
    assert abs(path_overlap-det)<3e-14
    assert abs(det.imag)>1e-3
    eps=cfg['axis_z_perturbation']
    nz=(1+eps)/sqrt(2+(1+eps)**2)
    p_tilt=(1+nz)/2
    weights_tilt=p_tilt**numbers.sum(1)*(1-p_tilt)**(4-numbers.sum(1))
    tilt=curvatures(simple,(simple_P,simple_Q),weights_tilt)/(p_tilt*(1-p_tilt))
    beta=cfg['inverse_temperature_times_gap']
    sector_Z=sum(comb(4,k)**2*np.exp(-beta*k) for k in range(5))
    err=cfg['ramsey_confidence_failure']
    nshots=ceil(2*log(2/err)/abs(det.imag)**2)
    # Adiabatic force dE/dh on the source clamp; its negative acts back on the clamp.
    work_slope=t/2*np.dot(masses,charge*np.sin(theta*charge/4))
    return dict(rail_gap=energy[1]-energy[0],p_mobile=p,q=q,
                probability_by_count=[float(masses[numbers.sum(1)==k].sum()) for k in range(5)],
                zero_flux_stiffness=t*q/8,elastic_energy_above_zero=raw+2*t,
                clamp_work_slope=work_slope, root_normalized_curvatures=root.tolist(),
                blind_normalized_curvatures=held.tolist(),blind_speed_factors=np.sqrt(held).tolist(),
                blind_signed_difference=held[0]-held[1], tilted_root_normalized_curvatures=tilt.tolist(),
                tilted_root_split=tilt[0]-tilt[1],
                loop_real=det.real,loop_imag=det.imag,ramsey_probability=(1+det.imag)/2,
                shots_to_resolve_sign_against_zero=nshots,
                thermal_excited_probability_bound=1-1/sector_Z,
                clean_preparation_minimum_energy=-4*g*np.linalg.norm(axes))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    result=evaluate(json.loads((HERE/'inputs.json').read_text(encoding='utf8')))
    target=HERE/'results.json'
    if args.check:
        validate_arrays(json.loads(target.read_text(encoding='utf8')),result)
    else:
        target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
