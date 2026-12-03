"""Independent on-shell helicity amplitudes, old singlet tomography and endpoint rank."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]], complex)
Z = np.diag([1, -1]).astype(complex)
SINGLET = np.array([0., 1., -1., 0.], complex)/np.sqrt(2)
PAULI = [X, Y, Z]


def spin_columns(mass, energy, angle):
    """The incoming antineutrino travels along z; outgoing wave in the xz plane."""
    sn, cs = np.sin(angle), np.cos(angle)
    e_out = energy/(1 + energy*(1-cs)/mass)
    outgoing = e_out*np.array([sn, 0., cs])
    recoil = np.array([0.,0.,energy])-outgoing
    e_e = mass+energy-e_out
    p_sigma = sum(p*s for p,s in zip(recoil,PAULI))
    assert np.isclose(e_e**2-recoil@recoil, mass**2)
    left_boost = ((e_e+mass)*I-p_sigma)/np.sqrt(2*(e_e+mass))
    right_boost = ((e_e+mass)*I+p_sigma)/np.sqrt(2*(e_e+mass))
    x = np.array([0.,1.], complex)
    x_prime = np.array([-np.sin(angle/2),np.cos(angle/2)], complex)
    j0 = np.vdot(x,x_prime)
    space = sum(-np.vdot(x,s@x_prime)*s for s in PAULI)
    norm = np.sqrt(e_out/(2*energy*mass))
    m_l = norm*left_boost@(j0*I+space)
    m_r = norm*right_boost@(j0*I-space)
    d = np.column_stack([np.kron(op,I)@SINGLET for op in [m_l,m_r]])
    y = (energy-e_out)/energy
    h = np.array([[(1-y)**2, -mass*y/(2*energy)],[-mass*y/(2*energy), 1.]])
    assert np.allclose(d.conj().T@d, h, atol=2e-13)
    return y, d, h


def branch(d, g):
    return d@g@d.conj().T


def learn(c):
    # Both separated spins are measured on independent copies in matched axes.
    return sum(np.trace(np.kron(s,t)@c)*np.kron(s,t)/4
               for s in [I,X,Y,Z] for t in [I,X,Y,Z])


def number(z):
    value=float(np.real(z))
    return 0. if abs(value)<1e-11 else round(value,9)


def report():
    m, e = 1., 0.82
    real = np.array([[0.49,0.21],[0.21,0.09]])
    imag_plus = np.array([[0.49,0.21j],[-0.21j,0.09]])
    imag_minus = imag_plus.conj()
    rows = []
    for degrees in (0,55,110,175,180):
        y,d,h=spin_columns(m,e,np.radians(degrees))
        lo,hi=np.linalg.eigvalsh(h)
        c=branch(d,real)
        assert np.allclose(learn(c), c)
        row={"angle_deg":degrees,"energy_recoil_fraction":number(y),
             "min_gram_eigenvalue":number(lo),"real_vertex_yield":number(np.trace(c))}
        if degrees<180:
            inv=np.linalg.pinv(d)
            recovered=inv@learn(c)@inv.conj().T
            assert np.allclose(real,recovered)
            vals,vecs=np.linalg.eigh(h)
            q=d@((vecs/np.sqrt(vals))@vecs.T)
            joint=q@Y@q.conj().T
            assert np.isclose(np.trace(branch(d,imag_plus)),np.trace(branch(d,imag_minus)))
            signed=np.trace(joint@branch(d,imag_plus))
            assert np.isclose(signed,-2*.21*np.sqrt(np.linalg.det(h)))
            row.update({"same_unpolarized_yield_for_opposite_phase":number(np.trace(branch(d,imag_plus))),
                        "signed_two_spin_readout_positive_phase":number(signed),
                        "signed_two_spin_readout_negative_phase":number(np.trace(joint@branch(d,imag_minus)))})
        else:
            assert abs(lo)<1e-12 and np.linalg.matrix_rank(d,tol=1e-12)==1
        rows.append(row)
    # Warm-start only at 55 degrees. Predict a second window from the reconstructed process.
    t0=np.radians(55.)
    _,d0,_=spin_columns(m,e,t0)
    inv0=np.linalg.pinv(d0)
    offsets=np.radians([-2.,-1.,0.,1.,2.])
    ds=[spin_columns(m,e,t0+t)[1] for t in offsets]
    cbar=sum(branch(d,real) for d in ds)/len(ds)
    ghat=inv0@learn(cbar)@inv0.conj().T
    delta=max(np.linalg.norm(d-d0,2) for d in ds)
    cap=(2*np.linalg.norm(d0,2)*delta+delta**2)*np.linalg.norm(real,2)*np.linalg.norm(inv0,2)**2
    err=np.linalg.norm(ghat-real,2)
    assert err<cap
    return {"mass":m,"incident_energy":e,"points":rows,
            "five_angle_aggregated_inverse_error":number(err),"rigorous_five_angle_upper_bound":number(cap),
            "unpolarized_counts_and_old_spin_pairs_have_different_information":True}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data=(json.dumps(report(),indent=2)+"\n").encode()
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        assert path.read_bytes()==data
        print("2542 independent",hashlib.sha256(data).hexdigest()[:12])
    else:
        path.write_bytes(data)
