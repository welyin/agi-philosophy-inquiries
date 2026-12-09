"""Integer one-curl transaction, exact partner constraint and harmonic polarization audit."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())
U,V,K1,K2 = [CFG[key] for key in ("U_tensor_electric","V_partner_density",
                                   "K1_single_curl","K2_double_curl")]
I3 = np.eye(3, dtype=int)
ROOT2 = np.sqrt(2.)
PAIRS = [(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)]


def cross(d):
    x,y,z = d
    return np.array([[0,-z,y],[z,0,-x],[-y,x,0]])


def kelvin(x):
    return np.array([x[i,j] if i==j else ROOT2*x[i,j] for i,j in PAIRS])


def as_tensor(v):
    t = np.zeros((3,3),dtype=complex)
    for a,(i,j) in zip(v, PAIRS):
        t[i,j] = t[j,i] = a if i==j else a/ROOT2
    return t


def one_shift(d,a,b):
    cx = np.outer(cross(d)[:,a], I3[b])
    return cx+cx.T


def real_shift(a,b):
    zero = (0,0,0)
    tensor = {}
    for axis in range(3):
        for site,w in [(zero,-1),(tuple(I3[axis]),1)]:
            tensor[site] = tensor.get(site,0)+w*one_shift(I3[axis],a,b)
    tensor = {k:v for k,v in tensor.items() if np.any(v)}
    partner = {}
    for site,T in tensor.items():
        for axis in range(3):
            for pos,w in [(site,-1),(tuple(np.array(site)+I3[axis]),1)]:
                partner[pos] = partner.get(pos,0)-w*T[axis]
    partner = {k:v for k,v in partner.items() if np.any(v)}
    assert np.array_equal(sum(tensor.values()),np.zeros((3,3)))
    assert np.array_equal(sum(partner.values()),np.zeros(3))
    for axis in range(3):
        assert np.array_equal(sum(k[axis]*v for k,v in partner.items()),np.zeros(3))
    return tensor,partner


def spectral(size,idx):
    k = 2*np.pi*np.array(idx)/size
    d = np.expm1(1j*k)
    C = cross(d)
    q2 = float(np.vdot(d,d).real)
    L1 = []
    for a,b in itertools.product(range(3),repeat=2):
        ell = one_shift(d,a,b)
        xs,ns = real_shift(a,b)
        fourier = lambda st: sum(np.exp(1j*np.dot(k,r))*v for r,v in st.items())
        np.testing.assert_allclose(fourier(xs),ell,atol=5e-15)
        np.testing.assert_allclose(fourier(ns),-(d@ell),atol=5e-15)
        L1.append(kelvin(ell))
    L2 = []
    for i,j in PAIRS:
        seed = np.zeros((3,3))
        seed[i,j] = seed[j,i] = 1
        ell = C@seed@C.T
        np.testing.assert_allclose(d@ell,0,atol=4e-15)
        L2.append(kelvin(ell))
    single = np.stack(L1,axis=1)
    double = np.stack(L2,axis=1)
    S1 = CFG["single_cosine_weight"]*(single@single.conj().T)
    S2 = (double*CFG["double_cosine_weights_xx_yy_zz_xy_xz_yz"])@double.conj().T
    B = np.stack([d@as_tensor(v) for v in np.eye(6)],axis=1)
    electric = U*np.eye(6)+V*B.conj().T@B
    vals,Q = np.linalg.eigh(electric)
    root = (Q*np.sqrt(vals))@Q.conj().T
    stiffness = K1*S1+K2*S2
    vals,P = np.linalg.eigh(root@stiffness@root)
    w = np.sqrt(np.maximum(vals,0.))
    w[abs(vals)<1.e-12]=0
    wT = np.sqrt(U*(K1*q2+K2*q2*q2))
    wM = np.sqrt((U+V*q2/2)*K1*q2/2)
    np.testing.assert_allclose(np.linalg.eigvalsh(S1),[0,q2/2,q2/2,q2,q2,q2],atol=5e-14)
    np.testing.assert_allclose(np.linalg.eigvalsh(S2),[0,0,0,q2*q2,q2*q2,q2*q2],atol=5e-14)
    np.testing.assert_allclose(w,np.sort([0,wM,wM,wT,wT,wT]),atol=3e-14)
    def response(t):
        E0 = kelvin(one_shift(d,*CFG["active_gate_ab"]))
        E = as_tensor(np.linalg.solve(root,P@(np.cos(t*w)*(P.conj().T@(root@E0)))))
        return E,-d@E
    return q2,wT,wM,response


def compact_factor(cutoff):
    length = CFG["compact_axis_quotient_length"]
    states = [p for p in itertools.product(range(-cutoff,cutoff+1),repeat=length) if sum(p)==0]
    lookup = {p:i for i,p in enumerate(states)}
    e = np.asarray(states,dtype=int)
    n = e-np.roll(e,1,axis=1)  # n_x=-D_z e, D_z multiplies by e^{ik}-1.
    H = np.diag((U*e**2+V*n**2/2).sum(axis=1))
    pairs = []
    h = K1*CFG["single_cosine_weight"]
    for i,state in enumerate(e):
        for site in range(length):
            end = state.copy()
            end[site] += 1
            end[(site+1)%length] -= 1
            j = lookup.get(tuple(end))
            if j is not None:
                H[i,j] -= h/2
                H[j,i] -= h/2
                pairs.append((i,j))
    levels,vecs = np.linalg.eigh(H)
    psi = vecs[:,0]
    ex = float(sum(psi[i]*psi[j] for i,j in pairs)/length)
    g = levels-levels[0]
    lines = []
    for m in (1,2):
        k = 2*np.pi*m/length
        q2 = abs(np.expm1(1j*k))**2
        read = np.sqrt(2/length)*np.cos(k*np.arange(length))
        weights_e = 2*g*(vecs.T@(psi*(e@read)))**2
        weights_n = 2*g*(vecs.T@(psi*(n@read)))**2
        np.testing.assert_allclose(weights_e.sum(),h*q2*ex,atol=2e-13)
        np.testing.assert_allclose(weights_n.sum(),h*q2*q2*ex,atol=2e-13)
        lines.append({"mode":m,"energy_weighted_E":weights_e.sum(),
                      "energy_weighted_n":weights_n.sum(),
                      "fraction_E_in_4_to_6_energy_band":weights_e[(g>=4)&(g<=6)].sum()/weights_e.sum()})
    return {"cutoff":cutoff,"states":len(states),"ground_without_additive_constant":levels[0],
            "gap_of_compact_factor":g[1],"mean_single_gate_cosine":ex,"spectral_sums":lines}


def compute():
    a,b = CFG["active_gate_ab"]
    tensor,partner = real_shift(a,b)
    normE = sum(np.vdot(x,x).real for x in tensor.values())
    normP = sum(np.vdot(x,x).real for x in partner.values())
    reports = {}
    for idx in CFG["indices"]:
        q2,T,M,_ = spectral(CFG["test_size"],idx)
        reports[str(idx)] = {"q_squared":q2,"TT_frequency":T,"TL_frequency":M}
    _,T,M,response = spectral(CFG["test_size"],CFG["mixed_direction"])
    phase = np.expm1(2j*np.pi/CFG["test_size"])
    tangent = np.array([-1,0,1])/ROOT2
    def expected(cT,cM):
        return [cT-cM,-cT,cT+cM,cM]
    def measure(t):
        E,n = response(t)
        v = np.array([E[0,0]/phase,E[0,2]/phase,E[2,2]/phase,
                      np.dot(tangent,n)/(-ROOT2*phase**2)])
        np.testing.assert_allclose(v,expected(np.cos(t*T),np.cos(t*M)),atol=3e-14)
        return v.real.tolist()
    times = CFG["read_times"]
    interval = CFG["time_window"]
    def window_cos(w):
        x,y = interval
        return (np.sin(w*y)-np.sin(w*x))/(w*(y-x))
    axes = []
    for size in CFG["box_sizes"]:
        q2,wT,wM,_ = spectral(size,[0,0,1])
        axes.append([size,wT,wM,np.sqrt(U*K2)*q2])
    all_project_out = all(bool(real_shift(a,b)[1]) for a,b in itertools.product(range(3),repeat=2))
    assert all_project_out and normE==12 and normP==10
    return {"integer_gate_real_tensor":{str(tuple(map(int,r))):v.tolist() for r,v in tensor.items()},
            "integer_gate_real_partner":{str(tuple(map(int,r))):v.tolist() for r,v in partner.items()},
            "work_tensor_partner_total_from_zero":[U*normE/2,V*normP/2,(U*normE+V*normP)/2],
            "each_elementary_single_gate_leaves_n_zero_subspace":all_project_out,
            "stiffness_eigenvalue_tests":reports,"axis_boxes_size_TT_TL_original":axes,
            "axis_doubling_ratios_TT_TL_original":
                [[a[j]/b[j] for j in (1,2,3)] for a,b in zip(axes,axes[1:])],
            "long_wavelength_speeds_TT_TL":[np.sqrt(U*K1),np.sqrt(U*K1/2)],
            "compact_axial_checks":[compact_factor(limit) for limit in CFG["compact_symmetric_cutoffs"]],
            "phase_locked_mixed_gate":{
                "columns":["E_xx/d","E_xz/d","E_zz/d","n_tangent/(-sqrt2*d^2)"],
                "times":times,"samples":[measure(t) for t in times],
                "uniform_time_window":interval,
                "average":expected(window_cos(T),window_cos(M))}}


def clean(x):
    if isinstance(x,(float,np.floating)):
        return 0. if abs(x)<1e-13 else float(f"{x:.11g}")
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):
        return [clean(v) for v in x]
    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result = clean(compute())
    path = HERE/"results.json"
    if parser.parse_args().check:
        assert result==json.loads(path.read_text(encoding="utf-8"))
        print("3299 OK")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
