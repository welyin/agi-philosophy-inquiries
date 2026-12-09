"""Two finite electrical pulses on the matched fermion and charged spring lattice."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
SIGMA = np.array([[[0,1],[1,0]], [[0,-1j],[1j,0]], [[1,0],[0,-1]]])


def links():
    p = json.loads((BASE/"../3377/inputs.json").read_text(encoding="utf8"))
    directions = np.vstack((np.zeros(3), np.eye(3)))
    offsets = directions-.25
    ref = np.linalg.norm(offsets, axis=1)
    offsets[:,0] += p["shear_Fxy"]*offsets[:,1]
    length = np.linalg.norm(offsets,axis=1)
    k0 = p["kappa_reference"]
    coeff = np.array(p["bare_reference_t_beta"])*np.sinh(k0*ref)
    amp = coeff/np.sinh(k0*length)
    ratio = p["contact_amplitude_ratio_A_over_B"]
    correction = sum(coeff*(1/np.tanh(k0*length)-1/np.tanh(k0*ref)))
    eps = p["onsites_reference"] + correction*np.array([ratio,1/ratio])
    rot = np.array(p["spin_angles_at_reference"])*length/ref
    mats = [a*(np.cos(r)*np.eye(2)+1j*np.sin(r)*np.einsum("i,ijk->jk",v,SIGMA))
            for a,r,v in zip(amp,rot,directions)]
    return directions, offsets, np.array(mats), (eps[1]-eps[0])/2


def root_function(e, v, f):
    return (v*f(e)) @ v.conj().T


def real_form(a):
    return np.block([[a.real,-a.imag],[a.imag,a.real]])


def ingredients(b, mass):
    ident = np.eye(2)
    h = np.block([[-mass*ident,b.conj().T],[b,mass*ident]])
    spring = mass**2*ident+b.conj().T@b
    return h,spring


def modes(b0, b1, db, mass, tau):
    h0,k0 = ingredients(b0,mass)
    h1,k1 = ingredients(b1,mass)
    ef,vf = np.linalg.eigh(h0)
    ef1,vf1 = np.linalg.eigh(h1)
    uf = root_function(ef1,vf1,lambda x:np.exp(-1j*tau*x))
    occ = abs(vf.conj().T@uf@vf[:,:2])**2
    fermion_work = ef @ occ.sum(axis=1) - ef[:2].sum()
    n_fermion = occ[2:].sum()
    eb,vb = np.linalg.eigh(k0)
    freq = np.sqrt(eb)
    static = ef1[:2].sum()+np.sqrt(np.linalg.eigvalsh(k1)).sum()
    # Two complex components: four real oscillators, vacuum symmetric covariance.
    omega0 = real_form(root_function(eb,vb,np.sqrt))
    dim = len(omega0)
    inv = np.linalg.inv(omega0)
    zero = np.zeros_like(omega0)
    vac = .5*np.block([[inv,zero],[zero,omega0]])
    w2,r = np.linalg.eigh(real_form(k1))
    w = np.sqrt(w2)
    c = (r*np.cos(w*tau)) @ r.T
    g = (r*(np.sin(w*tau)/w)) @ r.T
    h = (r*(w*np.sin(w*tau))) @ r.T
    prop = np.block([[c,g],[-h,c]])
    sigma = prop@vac@prop.T
    qq,pp = sigma[:dim,:dim],sigma[dim:,dim:]
    boson_work = .5*np.trace(real_form(k0)@qq+pp)-freq.sum()
    boson_quanta = .5*np.trace(omega0@qq+inv@pp)-dim/2
    qp = sigma[:dim,dim:]
    charge = np.trace(qp[:2,2:])-np.trace(qp[2:,:2])
    assert abs(charge) < 5e-13
    jf = np.block([[np.zeros((2,2)),db.conj().T],[db,np.zeros((2,2))]])
    fd = ef[2:,None]-ef[None,:2]
    fw = abs(vf[:,2:].conj().T@jf@vf[:,:2])**2
    bk = db.conj().T@b0+b0.conj().T@db
    bd = freq[:,None]+freq[None,:]
    bw = abs(vb.conj().T@bk@vb)**2/(4*freq[:,None]*freq[None,:])
    return (np.array([fermion_work,boson_work,n_fermion,boson_quanta/2]),
            (fd,fw,bd,bw), abs(static))


def run(n, amp, tau, port):
    lattice, offsets, bonds, mass = links()
    unit = np.array([1.,-2,1])/np.sqrt(6)
    phase = offsets@unit if port=="vector" else np.ones(4)
    totals = np.zeros(4)
    spectral_work = np.zeros(2)
    lines = {}
    static_max = direct_err = 0.
    for indices in itertools.product(range(n),repeat=3):
        k = 2*np.pi*np.array(indices)/n
        weights = np.exp(-1j*lattice@k)
        b0 = np.einsum("l,lij->ij",weights,bonds)
        b1 = np.einsum("l,lij->ij",weights*np.exp(1j*amp*phase),bonds)
        db = np.einsum("l,lij->ij",weights*1j*phase,bonds)
        finite,spec,static = modes(b0,b1,db,mass,tau)
        static_max = max(static_max,static)
        totals += finite
        for j in range(2):
            ds, ws = spec[2*j:2*j+2]
            spectral_work[j] += np.sum(4*ws*np.sin(ds*tau/2)**2/ds)
            for e,w in zip(ds.ravel(),ws.ravel()):
                lines.setdefault(round(float(e),9),np.zeros(2))[j] += w/n**3
        if port=="end_phase":
            sing = np.linalg.svd(b0,compute_uv=False)
            omega = np.sqrt(mass**2+sing**2)
            y = (sing*np.sin(amp/2)/omega)**2
            old = np.sum(2*omega*4*y*(1-y)*np.sin(omega*tau)**2)
            direct_err=max(direct_err,abs(old-finite[0]))
    assert static_max < 1e-12 and direct_err < 1e-12
    totals /= n**3
    active = [{"gap":e,"fermi_weight":w[0],"boson_weight":w[1]}
              for e,w in sorted(lines.items()) if max(w)>1e-11]
    onset = [next((r["gap"] for r in active if r[k]>1e-11),None)
             for k in ("fermi_weight","boson_weight")]
    return {"N":n,"amplitude":amp,"duration":tau,"port":port,
            "finite_work_per_cell":totals[:2].tolist(),
            "fermion_pairs_boson_pairs_per_cell":totals[2:].tolist(),
            "linear_work_div_amp_sq":(spectral_work/n**3).tolist(),
            "onset_above_weight_1e_minus11":onset,"first_active_lines":active[:4],
            "static_mismatch_max":static_max,"singular_channel_check":direct_err}


def calculate():
    out = {f"{port}_{a}_{t}":run(4,a,t,port)
           for port in ("vector","end_phase")
           for a,t in ((-.001,1.3),(.001,1.3),(.22,1.3),(.22,3.7))}
    for port in ("vector","end_phase"):
        weak=out[f"{port}_0.001_1.3"]
        neg=out[f"{port}_-0.001_1.3"]
        average=(np.array(weak["finite_work_per_cell"])+neg["finite_work_per_cell"])/2
        assert np.max(abs(average/1e-6
                          -weak["linear_work_div_amp_sq"])) < 2e-6
    assert abs(out["end_phase_0.22_3.7"]["finite_work_per_cell"][1])<1e-12
    assert min(out["vector_0.22_3.7"]["finite_work_per_cell"])>0
    return out


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    return (round(x,13) or 0.) if isinstance(x,float) else x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=rounded(calculate())
    path=BASE/"independent_results.json"
    if args.check:
        def compare(a,b):
            if isinstance(a,dict):
                return a.keys()==b.keys() and all(compare(a[k],b[k]) for k in a)
            if isinstance(a,list):
                return len(a)==len(b) and all(compare(c,d) for c,d in zip(a,b))
            return abs(a-b)<2e-11 if isinstance(a,float) else a==b
        assert compare(result,json.loads(path.read_text(encoding="utf8")))
        print("3383 finite pulse, charge balance, positive pair lines verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
