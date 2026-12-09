"""A single internal mass network for the active bands and the charge-carrying relays."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())
J = CFG["active_hopping"]
T = CFG["relay_arm"]
KAPPA = CFG["inverted_parallel_exchanges"]
SIGNS = np.array(list(itertools.product((-1,1),repeat=3)))
PAULI = np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]])


def mass_operator():
    cfg = CFG["internal_rung"]
    m = np.full((3,3),np.sqrt(cfg["links_13_23_squared"]))
    m[0,1] = m[1,0] = cfg["link_12"]
    np.fill_diagonal(m,cfg["diagonal"])
    return m


def bands(m,k,detuning=None):
    delta = KAPPA*m if detuning is None else detuning
    d2 = J**2*np.sum(np.sin(k)**2,axis=-1)
    b2 = 4*T**2*np.sum(np.sin(k/2)**2,axis=-1)
    trace = m*m+delta*delta+d2+2*b2
    product = (delta*m+b2)**2+delta**2*d2
    hi2 = (trace+np.sqrt(trace**2-4*product))/2
    return np.sqrt(product/hi2),np.sqrt(hi2)


def dense_check(masses):
    # In a fixed lab basis of the three internal sites build all 300 orbitals.
    m = mass_operator()
    k = np.array(CFG["spectrum_test_k"])
    rail = np.zeros((100,100),complex)
    local_sign = np.repeat([1,-1],2).tolist()+np.repeat([-KAPPA,KAPPA],48).tolist()
    odd = J*np.einsum("i,ijk->jk",np.sin(k),PAULI)
    rail[:2,2:4] = rail[2:4,:2] = odd
    for tau in range(2):
        for slot,s in enumerate(SIGNS):
            v = (T/np.sqrt(8))*np.einsum("i,ijk->jk",s*np.expm1(1j*s*k),PAULI)
            row = 4+48*tau+6*slot
            col = 2*tau
            rail[row:row+2,col:col+2] = v
            rail[col:col+2,row:row+2] = v.conj().T
    h = np.kron(rail,np.eye(3))+np.kron(np.diag(local_sign),m)
    levels = np.linalg.eigvalsh(h)
    predicted = []
    for mass in masses:
        low,high = bands(mass,k)
        pos = [low]*2+[high]*2+[KAPPA*mass]*46
        predicted += pos+[-e for e in pos]
    assert max(abs(levels-np.sort(predicted)))<2e-13
    return dict(active_plus_relay_orbitals=len(h),negative_orbitals=int(sum(levels<0)),
                bright_pairs=[[float(e) for e in bands(mass,k)] for mass in masses],
                dark_energies=(KAPPA*masses).tolist())


def axial_states(m,k):
    # Spin up in a fixed lab basis, keeping the true +z and -z branch phases.
    b = np.sqrt(4*T*T*np.sin(k/2)**2)
    original = np.zeros((len(k),4,4))
    original[:,range(4),range(4)] = [m,-m,-KAPPA*m,KAPPA*m]
    original[:,0,1] = original[:,1,0] = J*np.sin(k)
    original[:,0,2] = original[:,2,0] = b
    original[:,1,3] = original[:,3,1] = b
    energies,vec = np.linalg.eigh(original)
    energy = energies[:,2]
    vec = vec[:,:,2]
    vec *= np.where(vec[:,0]>=0,1,-1)[:,None]
    u = np.zeros((len(k),18),complex)
    u[:,:2] = vec[:,:2]
    v = T/np.sqrt(8)*SIGNS[:,2]*np.expm1(1j*k[:,None]*SIGNS[:,2])
    bright = np.zeros_like(v)
    np.divide(v,b[:,None],out=bright,where=b[:,None]!=0)
    u[:,2:10] = vec[:,2,None]*bright
    u[:,10:] = vec[:,3,None]*bright
    assert max(abs(np.sum(abs(u)**2,axis=1)-1))<1e-12
    return energy,u


def packet(m):
    r = CFG["ring"]
    length = r["L"]
    k = 2*np.pi*np.fft.fftfreq(length)
    carrier = 2*np.pi*r["carrier_index"]/length
    diff = (k-carrier+np.pi)%(2*np.pi)-np.pi
    shape = np.exp(-.25*(diff/r["sigma_k"])**2-1j*k*r["center_site"])
    shape /= np.linalg.norm(shape)
    energy,u = axial_states(m,k)
    densities = []
    x = np.arange(length)
    for time in [0]+r["times"]:
        psi = np.fft.ifft((shape*np.exp(-1j*energy*time))[:,None]*u,axis=0,norm="ortho")
        prob = np.sum(abs(psi)**2,axis=1)
        assert abs(prob.sum()-1)<1e-12 and prob[:8].sum()+prob[-8:].sum()<1e-12
        densities.append(prob)
    start = x@densities[0]
    rows = [dict(T=t,advance=x@p-start,rms_width=np.sqrt((x-x@p)**2@p))
            for t,p in zip(r["times"],densities[1:])]
    assert abs(rows[0]["advance"]/rows[0]["T"]-rows[1]["advance"]/rows[1]["T"])<1e-11
    return dict(mass=m,initial_mean=start,relay_probability=np.abs(shape)**2@np.sum(abs(u[:,2:])**2,axis=1),
                times=rows),densities


def pairs(masses):
    left,right = masses[0],masses[-1]
    out = []
    for index in CFG["pair"]["momentum_indices"]:
        k = 2*np.pi*index/CFG["ring"]["L"]
        ea,ua = axial_states(left,np.array([k]))
        eb,ub = axial_states(right,np.array([k]))
        splitting = (ea[0]-left)-(eb[0]-right)
        c2 = J*J+2*T*T/(1+KAPPA)
        soft = .5*c2*k*k*(1/left-1/right)
        visibility = ua[0,0].real*ub[0,0].real
        out.append(dict(index=index,k=k,swap_frequency=splitting,quadratic_prediction=soft,
                        density_form_factor=visibility,
                        signed_cosine_coincidence=[visibility*.5*np.cos(splitting*t)
                                                   for t in CFG["pair"]["times"]]))
    return out


def run():
    masses = np.linalg.eigvalsh(mass_operator())
    assert max(abs(masses-[.25,.5,.8]))<1e-14
    c2 = J*J+2*T*T/(1+KAPPA)
    coeff = []
    r = 2/(1+KAPPA)
    bound = J**2/3+r*T**2/12+(J**2+2*T**2)**2/(4*(KAPPA**2-1)*masses[0]**2)
    test_k = [.02,.1,.3]
    for m in masses:
        fourth = (-J**2/3-r*T**2/12+
                  ((r-2)*J**2*T**2+(r-1)**2*T**4)/((KAPPA**2-1)*m**2))
        ks = []
        for k in test_k:
            low,_ = bands(m,np.array([0.,0.,k]))
            ks.append((low**2-m*m)/k**2)
            assert abs(ks[-1]-c2)<=bound*k*k
        near,_ = bands(m,np.array([0.,0.,.01]))
        assert abs(((near**2-m*m)/.01**2-c2)/.01**2-fourth)<.002
        coeff.append(dict(mass=m,c2=c2,quartic_axis=fourth,finite_c2=ks,
                          fixed_relay_c2=J**2+2*m*T*T/(KAPPA*.5+m),
                          particle_hole_threshold=2*m,active_relay_threshold=(1+KAPPA)*m))
    rows = []
    probs = []
    for m in masses:
        row,density = packet(m)
        rows.append(row)
        probs.append(density)
    weights = np.array(CFG["ring"]["reference_probabilities"])
    assert abs(weights.sum()-1)<1e-14
    mixed = np.einsum("f,ftx->tx",weights,probs)
    x = np.arange(CFG["ring"]["L"])
    cfg = CFG["strain"]
    lengths = np.exp(cfg["u"]*np.array([1.,-1.,0.]))
    d = np.exp(-cfg["log_slope"]*(lengths-1))
    # Fixed index flux in zx plane. Differentiate same physical hopping used twice.
    c_zx = c2*d[2]*d[0]
    stress = cfg["log_slope"]*lengths[0]*c_zx
    return dict(masses=masses.tolist(),physical_spectrum=dense_check(masses),finite_axis_k=test_k,
                dispersion=coeff,packets=rows,pairs=pairs(masses),
                mixture_advances=((mixed[1:]-mixed[0])@x).tolist(),
                uniform_relative_error_limit_at_norm_point05=bound*.05**2/c2,
                strain=dict(lab_c2=(lengths**2*d**2*c2).tolist(),
                            m_times_zx_splitting_per_flux=c_zx,m_times_zx_force_per_flux=stress))


def close(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(close(x[k],y[k]) for k in x)
    if isinstance(x,list):
        return len(x)==len(y) and all(close(a,b) for a,b in zip(x,y))
    return math.isclose(x,y,abs_tol=2e-10,rel_tol=2e-8)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    output = run()
    path = HERE/"results.json"
    if p.parse_args().check:
        assert close(output,json.loads(path.read_bytes()))
        print("3503 OK: simultaneous mass exchange, full 300 rails, packets and two-particle readout")
    else:
        path.write_text(json.dumps(output,indent=2)+"\n",encoding="utf8")
