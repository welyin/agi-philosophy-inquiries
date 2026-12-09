"""Charged Clifford bonds, exact all-momentum transfer limits and drift-time data."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
P = json.loads((HERE/"inputs.json").read_bytes())
I = np.eye(2)
X = np.array([[0,1],[1,0]])
Y = np.array([[0,-1j],[1j,0]])
Z = np.diag([1.,-1.])


def product(sequence):
    result = np.ones((1,1))
    for x in sequence:
        result = np.kron(result,x)
    return result


G = np.array([product([Z]*i+[a]+[I]*(2-i)) for a in (X,Y) for i in range(3)]+[product([Z]*3)])


def energy(m,j,k):
    return np.sqrt(m*m+4*np.sum((j*np.sin(k/2))**2,axis=-1))


def hamiltonian(m,j,k):
    return m*G[6]+np.einsum("i,ijk->jk",j*np.sin(k),G[:3])+np.einsum("i,ijk->jk",j*(1-np.cos(k)),G[3:6])


def check_bonds():
    for a in range(7):
        for b in range(7):
            assert np.allclose(G[a]@G[b]+G[b]@G[a],2*(a==b)*np.eye(8),atol=1e-14)
    n = 5
    twist = np.array([.13,-.18,.22,.31,-.4])
    ph = np.array([-.27,.33,.59,-.47,.22])
    def edge(phase):
        shift = np.zeros((n,n),complex)
        shift[np.arange(n),(np.arange(n)+1)%n] = np.exp(1j*phase)
        return shift
    for i in range(3):
        s = 1j*G[i+3]@G[i]
        def fold(a):
            v = edge(a)
            controlled = (np.kron(v,(np.eye(8)+s)/2)+np.kron(v.conj().T,(np.eye(8)-s)/2))
            return np.kron(np.eye(n),G[i+3])@controlled
        r = fold(twist)
        gauge = np.kron(np.diag(np.exp(1j*ph)),np.eye(8))
        assert np.allclose(r,r.conj().T) and np.allclose(r@r,np.eye(8*n))
        assert np.allclose(fold(twist+ph-np.roll(ph,-1)),gauge@r@gauge.conj().T)


def identified_masses():
    prior = json.loads((HERE/P["masses_from"]).read_bytes())["internal_rung"]
    m = np.full((3,3),np.sqrt(prior["links_13_23_squared"]))
    np.fill_diagonal(m,prior["diagonal"])
    m[0,1] = m[1,0] = prior["link_12"]
    return np.linalg.eigvalsh(m)


def velocity_limits(m,j):
    caps = []
    for n in (1,2,3):
        b = 2*j*np.sqrt(n)/(np.hypot(m,2*j*np.sqrt(n))+m)
        a = m*m/(4*j*j)
        s = np.sqrt(a*(a+n))-a
        rad = 2*np.arcsin(np.sqrt(s/n))
        k = np.r_[np.full(n,rad),np.zeros(3-n)]
        v = np.linalg.norm(j*j*np.sin(k)/energy(m,j,k))
        assert abs(v-j*b)<1e-13
        corner = np.r_[np.full(n,np.pi),np.zeros(3-n)]
        assert abs((energy(m,j,corner)-m)/(2*j*np.sqrt(n))-b)<1e-14
        caps.append(b)
    k,q = (np.array(P["finite_transfer"][name]) for name in ("k","q"))
    photon = energy(0.,j,q)
    a,b = energy(m,j,k),energy(m,j,k-q)
    assert abs(a-b)<caps[-1]*photon and a+b>=np.hypot(2*m,photon)
    return dict(mass=m,J=j,normalized_axis_face_body_cap=caps,minimum_pair_gap=2*m,
                finite_matter_transfer=a-b,reference_lattice_photon=photon)


def strain(m,j):
    cfg = P["strain"]
    k = np.array(cfg["k"])
    signs = np.array([1,-1,0])
    def links(u):
        return j*np.exp(-cfg["gamma"]*(np.exp(signs*u)-1))
    u = cfg["u"]
    length = np.exp(signs*u)
    current_j = links(u)
    e = energy(m,current_j,k)
    h = hamiltonian(m,current_j,k)
    vals,v = np.linalg.eigh(h)
    assert np.allclose(vals,np.r_[np.full(4,-e),np.full(4,e)])
    step = 1e-5
    work_force = 4*cfg["gamma"]*sum(signs*length*(current_j*np.sin(k/2))**2)/e
    direct_force = -(np.linalg.eigvalsh(hamiltonian(m,links(u+step),k))[-1]
                     -np.linalg.eigvalsh(hamiltonian(m,links(u-step),k))[-1])/(2*step)
    assert abs(work_force-direct_force)<2e-8
    axis = 0
    vertex = current_j[axis]*(G[axis]*np.cos(k[axis])+G[axis+3]*np.sin(k[axis]))
    group = current_j**2*np.sin(k)/e
    strength = np.linalg.norm(v[:,4:].conj().T@vertex@v[:,:4])**2
    assert abs(strength-4*(current_j[axis]**2-group[axis]**2))<2e-12
    return dict(mass=m,J=j,E=e,physical_velocity=(length*group).tolist(),fixed_k_shear_force=work_force,
                x_index_current_interband_strength=strength)


def drift(m):
    light = 1e9*P["distance_m"]/P["c_m_per_s"]
    r = 1+np.array(P["kinetic_MeV"])/P["electron_rest_MeV"]
    times = np.array(P["time_ns"])
    err = P["absolute_time_error_ns"]
    continuum = light/np.sqrt(1-1/r**2)
    rlo = np.maximum(0,(1-(continuum/(times-err))**2)/(r*r-1))
    rhi = (1-(continuum/(times+err))**2)/(r*r-1)
    rows = []
    for j in P["hopping_copies"]:
        s = m*m*(r*r-1)/(4*j*j)
        assert max(s)<1  # At these energies axis and body are the slowest/fastest directions.
        for n in (1,2,3):
            predicted = continuum/np.sqrt(1-s/n)
            rows.append(dict(J=j,equal_components=n,flight_ns=predicted.tolist(),
                             time_residual_ns=(predicted-times).tolist(),
                             within_reported_timing=(abs(predicted-times)<=err).tolist()))
    axial_lo,axial_hi = m/(2*np.sqrt(rhi[1])),m/(2*np.sqrt(rlo[1]))
    assert math.ceil(axial_lo)==math.floor(axial_hi)==2
    at_fast_edge = (light/(times[1]-err))**2
    values = np.roots([m*m/(4*4**2),-(1-at_fast_edge),at_fast_edge])
    recalibrated = np.sort(P["electron_rest_MeV"]*(np.sqrt(1+values)-1))
    heat_r = 1+1.6/P["electron_rest_MeV"]
    heat_time = light/np.sqrt((1-1/heat_r**2)*(1-m*m*(heat_r**2-1)/16))
    return dict(light_ns=light,energy_unit_MeV=P["electron_rest_MeV"]/m,
                lattice_fm_by_copy=[P["hbar_c_MeV_fm"]*m/(j*P["electron_rest_MeV"]) for j in P["hopping_copies"]],
                continuum_ns=continuum.tolist(),R_intervals=np.stack([rlo,rhi],axis=1).tolist(),
                all_three_R_intersection=[max(rlo),min(rhi)],middle_axial_J_interval=[axial_lo,axial_hi],
                four_paths_mid_time_edge_axial_kinetics=recalibrated.tolist(),
                two_paths_axial_time_ns_at_1p6_MeV=heat_time,rows=rows)


def compute():
    check_bonds()
    masses = identified_masses()
    return dict(positive_states_per_cell=12,negative_states_per_cell=12,source_masses=masses.tolist(),
                velocity=[velocity_limits(m,j) for j in P["hopping_copies"] for m in masses],
                mechanical=[strain(m,j) for j in (1.,4.) for m in masses],
                identified_electron_drift=drift(masses[P["electron_flavor"]]))


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if isinstance(a,bool):
        return a==b
    return math.isclose(a,b,rel_tol=2e-9,abs_tol=2e-11)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    values = compute()
    path = HERE/"results.json"
    if parser.parse_args().check:
        assert equal(values,json.loads(path.read_bytes()))
        print("3509 OK: charged bonds, sharp finite transfers, shear and three independent drift readings")
    else:
        path.write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
