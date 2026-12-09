"""Retarded sixteen-orbital response on the actual shared links of each of six faces."""
import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
COLOR = np.array([[1.,-1,0,0],[1.,1,-1,-1],[0.,0,1,-1]])/np.array([[math.sqrt(2)],[2],[math.sqrt(2)]])
H = np.array([1.,-1,0,0])
V = np.array([0.,0,0.25,-0.25])
THETA, INERTIA, N = math.pi/2, 1e4, 96
LABELS = [axis+color for axis in "xyzs" for color in ("H","Y","Z")]


def background(axis,site,theta,vlink):
    if axis==1:
        return -theta*site[0]*H
    if axis==3:
        return vlink
    return np.zeros(4)


def face(i,j,k,theta,vlink):
    eye = np.eye(4)
    corners = [np.zeros(4),eye[i],eye[j],np.zeros(4)]
    axes, signs = (i,j,i,j), (1,1,-1,-1)
    ham = np.zeros((16,16),complex)
    vertices = np.zeros((12,16,16),complex)
    diam = np.zeros((12,12,16,16),complex)
    curl = np.zeros(4,complex)
    flux = np.zeros(4)
    for edge,(axis,sgn,site) in enumerate(zip(axes,signs,corners)):
        alpha = sgn*background(axis,site,theta,vlink)
        flux += alpha
        factor = sgn*np.exp(1j*(k@site))
        curl[axis] += factor
        for c in range(4):
            u,v = 4*edge+c,4*((edge+1)%4)+c
            t = -np.exp(1j*alpha[c])
            ham[v,u] += t
            ham[u,v] += t.conjugate()
            for a in range(3):
                ind = 3*axis+a
                vertices[ind,v,u] += factor*COLOR[a,c]*1j*t
                vertices[ind,u,v] -= factor*COLOR[a,c]*1j*t.conjugate()
                for b in range(3):
                    q = COLOR[a,c]*COLOR[b,c]
                    diam[ind,3*axis+b,v,u] -= q*t
                    diam[ind,3*axis+b,u,v] -= q*t.conjugate()
    energy,states = np.linalg.eigh(ham)
    occupied,empty = states[:,:4],states[:,4:]
    gap = (energy[4:,None]-energy[None,:4]).ravel()
    a = (empty.conj().T@vertices@occupied).reshape(12,-1).T
    b = (occupied.conj().T@vertices@empty).transpose(0,2,1).reshape(12,-1).T
    contact = np.einsum("ua,ijuv,va->ij",occupied.conj(),diam,occupied,optimize=True)
    static = np.kron(np.outer(curl.conj(),curl), (COLOR*np.cos(flux/4))@COLOR.T/8)
    sites = [np.zeros(4),eye[i],eye[i]+eye[j],eye[j]]
    densities = np.array([np.diag(np.concatenate([gen*np.exp(1j*k@site) for site in sites]))
                          for gen in COLOR])
    charge_a = (empty.conj().T@densities@occupied).reshape(3,-1).T
    charge_b = (occupied.conj().T@densities@empty).transpose(0,2,1).reshape(3,-1).T
    gradient = np.kron((np.exp(1j*k)-1)[:,None],np.eye(3))
    assert np.max(abs(a@gradient+1j*gap[:,None]*charge_a))<3e-14
    assert np.max(abs(b@gradient-1j*gap[:,None]*charge_b))<3e-14
    return gap,a,b,contact,static,charge_a,charge_b


def spectral(axis,number,theta,vlink):
    k = np.eye(4)[axis]*2*math.pi*number/N
    faces = [face(i,j,k,theta,vlink) for i,j in combinations(range(4),2)]
    gap,a,b = [np.concatenate([f[i] for f in faces]) for i in range(3)]
    contact,static = [sum(f[i] for f in faces) for i in (3,4)]
    qa,qb = [np.concatenate([f[i] for f in faces]) for i in (5,6)]
    def gram(amp,weight):
        return amp.conj().T@(weight[:,None]*amp)
    berry = gram(a,1/gap**2)-gram(b,1/gap**2)
    assert np.max(abs(berry))<2e-14
    assert np.max(abs(contact-gram(a,1/gap)-gram(b,1/gap)-static))<2e-14
    def mass(omega):
        val = gram(a,1/(gap**2*(gap-omega)))+gram(b,1/(gap**2*(gap+omega)))
        return (val+val.conj().T)/2
    def raw(omega):
        return contact-gram(a,1/(gap-omega))-gram(b,1/(gap+omega))
    def response(omega,mode):
        charge = -(qa.conj().T@((a@mode)/(gap-omega))+qb.conj().T@((b@mode)/(gap+omega)))
        slope = gram(a,1/(gap**2*(gap-omega)**2))-gram(b,1/(gap**2*(gap+omega)**2))
        norm = np.vdot(mode,(np.eye(12)*INERTIA+mass(omega)+omega*slope/2)@mode).real
        return charge,norm
    assert np.max(abs(raw(.1)-static+.01*mass(.1)))<2e-14
    return gap,static,mass,response


def spectra(axis,number,theta,vlink):
    gap,k,mass,response = spectral(axis,number,theta,vlink)
    khat = 2*math.sin(math.pi*number/N)
    max_freq = khat/math.sqrt(8*INERTIA)
    zero = mass(0)
    # All matrix Loewner inequalities and all polarization mixtures are covered.
    bound = np.linalg.eigvalsh(zero)[-1]/(1-max_freq/min(gap))
    seeds = [4,5]  # designated measured y-link Y/Z
    output = {}
    for seed in seeds:
        idx = [seed]
        representative = abs(mass(max_freq))+abs(k)
        while True:
            more = list(np.flatnonzero(representative[idx,:].max(axis=0)>1e-11))
            new = sorted(set(idx+more))
            if new==idx:
                break
            idx = new
        w = np.ix_(idx,idx)
        stiff = k[w]
        def eigen(omega):
            g,u = np.linalg.eigh(np.eye(len(idx))*INERTIA+mass(omega)[w])
            root = (u/np.sqrt(g))@u.conj().T
            eigenvalues,vectors = np.linalg.eigh(root@stiff@root)
            vec = root@vectors
            vec /= np.sqrt((abs(vec)**2).sum(axis=0))
            return eigenvalues,vec
        branches = []
        for z in range(len(idx)):
            omega = max_freq
            for _ in range(5):
                vals,vec = eigen(omega)
                omega = math.sqrt(max(0,vals[z]))
            if omega<1e-8:
                continue
            vals,vec = eigen(omega)
            err = (stiff-omega**2*(INERTIA*np.eye(len(idx))+mass(omega)[w]))@vec[:,z]
            assert np.linalg.norm(err)<1e-12
            weights = abs(vec[:,z])**2
            mode = np.zeros(12,complex)
            mode[idx] = vec[:,z]
            density,norm = response(omega,mode)
            grad = np.exp(2j*math.pi*number/N)-1
            gauss = density+1j*omega*INERTIA*grad.conjugate()*mode[3*axis:3*axis+3]
            assert np.max(abs(gauss))<4e-12
            branches.append({"omega":omega,"overlap_on_prepared_link":float(weights[idx.index(seed)]),
                             "link_fractions":[float(x) for x in weights],
                             "density_norm":float(np.linalg.norm(density)),
                             "positive_frequency_source_residue":float(weights[idx.index(seed)]/(2*omega*norm))})
        best = max(branches,key=lambda x:x["overlap_on_prepared_link"])
        output[LABELS[seed]] = {"coupled_links":[LABELS[i] for i in idx],"poles":branches,
                                "principal_frequency":best["omega"],
                                "static_BO_frequency":float(np.sqrt(k[seed,seed].real/INERTIA)),
                                "M0_yy":float(zero[seed,seed].real)}
    return {"direction":"xz"[axis//2],"mode_number":number,"gap":float(min(gap)),
            "positive_mass_uniform_upper_bound":float(bound),
            "Im_M_xH_yY_at_upper_frequency":float(mass(max_freq)[0,4].imag),"readouts":output}


def evaluate_window(theta,vlink,numbers):
    rows = [spectra(axis,n,theta,vlink) for n in numbers for axis in (0,2)]
    comparisons = []
    for x,z in zip(rows[::2],rows[1::2]):
        r = {}
        for color in ("yY","yZ"):
            r[color] = x["readouts"][color]["principal_frequency"]/z["readouts"][color]["principal_frequency"]
        dy = abs(x["readouts"]["yY"]["principal_frequency"]-z["readouts"]["yY"]["principal_frequency"])
        poles = z["readouts"]["yY"]["poles"]
        residue_frac = min(p["positive_frequency_source_residue"] for p in poles)/sum(
            p["positive_frequency_source_residue"] for p in poles)
        comparisons.append({"n":x["mode_number"],"Y_x_over_z":r["yY"],"Z_x_over_z":r["yZ"],
                            "double_ratio":r["yY"]/r["yZ"],"Y_directional_beat_period":2*math.pi/dy,
                            "Y_z_secondary_fraction_among_low_positive_residues":residue_frac})
    return {"flux_angle":theta,"self_link_phases":vlink.tolist(),"retarded_modes":rows,
            "ratios":comparisons}


def compute():
    strong = evaluate_window(THETA,V,(1,4,12,24))
    weak_v = math.pi*np.array([-.25,.75,.25,-.75])
    weak = evaluate_window(math.pi/6,weak_v,(1,12))
    # Diagonal clamped self-link phases drop out of each isolated face's neutral response.
    a = spectral(2,12,math.pi/6,V)
    b = spectral(2,12,math.pi/6,weak_v)
    assert np.max(abs(a[2](.004)-b[2](.004)))<2e-13
    return {"inertia":INERTIA,"size":N,"strong_constrained":strong,"weak_stability_tested":weak}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return math.isclose(a,b,rel_tol=2e-7,abs_tol=1e-10)
    return a==b


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    data = compute()
    target = HERE/"independent_results.json"
    if parser.parse_args().check:
        assert close(data,json.loads(target.read_bytes()))
        for script in ("criterion.py","stability.py"):
            subprocess.run([sys.executable,"-B",str(HERE/script),"--check"],check=True)
    else:
        target.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("3344 full particle-hole, contact, Gauss and polarization kernels verified")
