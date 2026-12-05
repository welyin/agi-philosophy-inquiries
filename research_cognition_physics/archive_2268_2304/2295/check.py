"""Work and complete cut traction for a strained three-packet tetrahedral specimen."""
import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import permutations
import json
from math import exp, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I3 = np.eye(3)
VERTICES = np.array([[1,1,1], [1,-1,-1], [-1,1,-1], [-1,-1,1]])/(2*sqrt(2))
EDGES = [(0,1),(1,2),(2,0),(0,3),(1,3),(2,3)]
VECTORS = np.array([VERTICES[j]-VERTICES[i] for i,j in EDGES])
WORDS = list(permutations(range(3)))


def perm(i,j):
    out=[]
    for word in WORDS:
        b=list(word)
        b[i],b[j]=b[j],b[i]
        out.append(WORDS.index(tuple(b)))
    return np.eye(6)[:,out]


SWAPS = np.array([perm(i,j) for i,j in EDGES[:3]])


def read(name):
    return json.loads((HERE/name).read_bytes())


def rounded(x):
    v=round(float(x),10)
    return v if v else 0.


def matrix(x):
    return [[rounded(y) for y in row] for row in x]


def direction(v):
    unit=np.array(v)/np.linalg.norm(v)
    return (3*np.outer(unit,unit)-I3)/2


def spectrum(j):
    a,b,c=j
    r=sqrt(a*a+b*b+c*c-a*b-b*c-c*a)
    return r,(3*np.array(j)-sum(j))/(2*r)


def shapes():
    dirs=[]
    for a,b in [(0,1),(0,2),(1,2)]:
        for s in [1,-1]:
            v=np.zeros(3)
            v[a],v[b]=1,s
            dirs.append(direction(v))
    return np.array(dirs)


def steps(shape, amplitude):
    eigen,axes=np.linalg.eigh(shape)
    F=(axes*np.exp(amplitude*eigen)) @ axes.T
    np.testing.assert_allclose(np.linalg.det(F),1.,atol=1e-14)
    lengths=np.linalg.norm(VECTORS @ F.T,axis=1)
    return lengths


def check():
    cfg=read("inputs.json")
    cal=read(cfg["packet_calibration"])
    old=read(cfg["heat_and_ancestral_supply"])
    root=Fraction(old["source_ready_per_original_root"])
    assert root==Fraction(81,16384)
    p_minus,p_zero,p_plus=old["A"]["ideal_frequency_selected_coin"]["heat_decrease_zero_increase"]
    j0=np.array(cal["exchange_J12_J23_J31"])
    r,der=spectrum(j0)
    thermal=1/(1+exp(2*cal["beta_J0"]*r))
    np.testing.assert_allclose([p_minus,p_zero,p_plus],[thermal/3,2/3,(1-thermal)/3],atol=1e-10)
    slopes=np.array(cfg["exchange_slopes_J0_per_edge_unit"])
    preload=np.array(cfg["rest_tensions_of_three_neutral_rods_J0_per_length"])
    stiffness=cfg["neutral_rod_stiffness_J0_per_length_squared"]
    natural=1-preload/stiffness
    np.testing.assert_allclose(np.linalg.norm(VECTORS,axis=1),1.)
    volume=abs(np.linalg.det(VERTICES[1:]-VERTICES[0]))/6
    modes=shapes()
    X=modes.reshape(6,9)
    assert np.linalg.matrix_rank(X,tol=1e-12)==5
    assert all(np.linalg.matrix_rank(np.delete(X,k,axis=0),tol=1e-12)==5 for k in range(6))
    assert np.linalg.matrix_rank(X[2:],tol=1e-12)==4
    np.testing.assert_allclose(np.sum(modes,axis=0),0,atol=2e-15)
    hold=direction([1,1,1])
    mix=np.array([1,-1,1,-1,1,-1])/3
    np.testing.assert_allclose(np.einsum('a,aij->ij',mix,modes),hold,atol=2e-15)

    def exchange_values(length):
        return j0+slopes*(length[:3]-1)

    def stored_rod_change(length):
        return stiffness/2*sum((length[3:]-natural)**2-(1-natural)**2)

    h0=np.einsum('i,ijk->jk',j0,SWAPS)
    E0,U0=np.linalg.eigh(h0)
    out={}
    eta=cfg["strain_amplitude"]
    final_length=steps(hold,eta)
    rf,_=spectrum(exchange_values(final_length))
    hf=np.einsum('i,ijk->jk',exchange_values(final_length),SWAPS)
    Ef,Uf=np.linalg.eigh(hf)
    count=cfg["midpoint_slices"]
    duration=cfg["ramp_duration_hbar_over_J0"]
    unitary=np.eye(6,dtype=complex)
    for i in range(count):
        length=steps(hold,eta*(i+.5)/count)
        h=np.einsum('i,ijk->jk',exchange_values(length),SWAPS)
        values,vectors=np.linalg.eigh(h)
        unitary=((vectors*np.exp(-1j*duration*values/count)) @ vectors.T) @ unitary
    # Uniform Duhamel bound for the continuous ramp's unitary vs midpoint slicing.
    u_err=duration*eta*exp(eta)*sum(abs(slopes))/(4*count)
    for heat,sign in [("coin_up",-1),("coin_down",1)]:
        selection=U0[:,np.isclose(E0,sign*r)]
        proj=selection @ selection.T
        # Conditional on a true first coin transfer, retain the exact ordered-word input.
        other=U0[:,np.isclose(E0,-sign*r)]
        rho_vec=proj @ SWAPS[0] @ other @ other.T @ np.eye(6)[:,0]
        rho_vec/=np.linalg.norm(rho_vec)
        sw=np.einsum('a,iab,b->i',rho_vec,SWAPS,rho_vec)
        np.testing.assert_allclose(sw,sign*der,atol=2e-14)
        tensions=np.r_[sw*slopes,preload]
        work_tensor=np.einsum('i,ia,ib->ab',tensions,VECTORS,VECTORS)
        # Each jaw balances all the incident edge forces on its own named vertex.
        jaw=np.zeros_like(VERTICES)
        for q,(i,j) in enumerate(EDGES):
            jaw[i]-=tensions[q]*VECTORS[q]
            jaw[j]+=tensions[q]*VECTORS[q]
        np.testing.assert_allclose(jaw.sum(axis=0),0,atol=1e-14)
        np.testing.assert_allclose(np.cross(VERTICES,jaw).sum(axis=0),0,atol=1e-14)
        np.testing.assert_allclose(VERTICES.T @ jaw,work_tensor,atol=1e-14)
        reads=np.einsum('aij,ij->a',modes,work_tensor)
        expected=reads @ mix
        np.testing.assert_allclose(np.sum(jaw*(VERTICES @ hold.T)),expected,atol=2e-15)
        # Independent finite-strain check of the held direction by exact spectral energy.
        def equilibrium_work(amplitude):
            length=steps(hold,amplitude)
            return sign*(spectrum(exchange_values(length))[0]-r) + stored_rod_change(length)
        d=1e-5
        np.testing.assert_allclose((equilibrium_work(d)-equilibrium_work(-d))/(2*d),
                                   expected,atol=1e-8)
        moved=unitary @ rho_vec
        opposite=Uf[:,np.isclose(Ef,-sign*rf)]
        predicted_flip=float(np.linalg.norm(opposite.T @ moved)**2)
        exact_work=float(np.vdot(moved,hf @ moved).real-sign*r+stored_rod_change(final_length))
        np.testing.assert_allclose(exact_work,equilibrium_work(eta)-2*sign*rf*predicted_flip,
                                   atol=1e-10)
        out[heat]={"tensions_times_original_length":list(map(rounded,tensions)),
                   "external_jaw_forces":matrix(jaw),
                   "six_linear_work_reads":list(map(rounded,reads)),
                   "seventh_linear_work_prediction":rounded(expected),
                   "held_work_quasistatic":rounded(equilibrium_work(eta)),
                   "held_work_finite_duration":rounded(exact_work),
                   "opposite_shell_at_final_amplitude":rounded(predicted_flip),
                   "opposite_shell_certified_interval":[rounded(max(0,sqrt(predicted_flip)-u_err)**2),
                           rounded(min(1,sqrt(predicted_flip)+u_err)**2)]}

    # Two competing strain-responsive supports have the same positive stiffness,
    # rest energy and full work for every diagonal stretch, for either coin value.
    brace_k=cfg["competing_parallel_brace_stiffness"]
    delta=cfg["competing_rest_length_offset"]
    def brace(length,s):
        xy_plus,xy_minus=length[3],length[1]
        return brace_k/2*((xy_plus-1-s*delta)**2+(xy_minus-1+s*delta)**2)
    np.testing.assert_allclose(VECTORS[3,:2]**2,[.5,.5],atol=1e-15)
    for phase in np.linspace(-.15,.15,17):
        length=steps(np.diag([.75,-1,.25]),phase)
        np.testing.assert_allclose(brace(length,+1),brace(length,-1),atol=1e-14)
    shear=np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,0.]])
    np.testing.assert_allclose(np.einsum('aij,ij->a',modes[2:],shear),0.,atol=2e-15)
    shear_length=steps(shear,eta)
    difference=brace(shear_length,+1)-brace(shear_length,-1)
    np.testing.assert_allclose(difference,-4*brace_k*delta*np.sinh(eta),atol=1e-14)
    signal=p_plus*out["coin_up"]["seventh_linear_work_prediction"]-p_minus*out["coin_down"]["seventh_linear_work_prediction"]
    return {"round":2295,"units":"W and dW/deta in J0; force in J0/l0",
            "initial_volume_in_l0_cubed":rounded(volume),"probabilities_negative_zero_positive":[p_minus,p_zero,p_plus],
            "root_ready_fraction":str(root),"linear_read_rank":5,"rank_without_both_xy_directions":4,
            "six_axes":"xy+,xy-,xz+,xz-,yz+,yz-","two_thermal_outcomes":out,
            "all_ready_signed_thermal_step_times_seventh_work_slope":rounded(signal),
            "per_original_root_same_signed_read":rounded(float(root)*signal),
            "finite_rate_unitary_error_bound":rounded(u_err),
            "matched_supports_hidden_shear_work_difference":rounded(difference),
            "signed_pressure_convention":"compressive pressure tensor is minus the tensile cut work tensor divided by current volume"}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    opts=parser.parse_args()
    data=(json.dumps(check(),indent=2)+"\n").encode()
    target=HERE/"results.json"
    if opts.check:
        if target.read_bytes()!=data: raise SystemExit("Changed cut work, heat or finite-strain result")
    else:
        target.write_bytes(data)
    print("2295",sha256(data).hexdigest()[:12])
