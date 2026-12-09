"""Exact integer stencils, homogeneous jets, full periodic Cotton spectrum and source readout."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
AXES = np.eye(3, dtype=int)
ORIGIN = (0, 0, 0)
PAIRS = [(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)]
NAMES = ["xx","yy","zz","xy","xz","yz"]
WEIGHTS = np.array([1.,1.,1.,.5,.5,.5])


def cross(v):
    a,b,c = v
    return np.array([[0,-c,b],[c,0,-a],[-b,a,0]])


def pack(t):
    return np.stack([t[...,i,j]/math.sqrt(w) for (i,j),w in zip(PAIRS,WEIGHTS)],axis=-1)


def add(a,b):
    return tuple(x+y for x,y in zip(a,b))


def accumulate(record, at, value):
    record[at] = record.get(at,0) + value


def clean(record):
    return {k:v for k,v in record.items() if np.any(v)}


def templates():
    curls = {tuple(axis):cross(axis) for axis in AXES}
    curls[ORIGIN] = -sum(curls.values())
    stencils = []
    for i,j in PAIRS:
        seed = np.zeros((3,3),dtype=int)
        seed[i,j] = seed[j,i] = 1
        double = {}
        for a,ca in curls.items():
            for b,cb in curls.items():
                accumulate(double,add(a,b),ca@seed@cb.T)
        stencil = {}
        for a,ca in curls.items():
            for b,gb in double.items():
                accumulate(stencil,add(a,b),ca@(2*gb-AXES*np.trace(gb)))
        stencils.append(clean(stencil))
    return stencils


def divergence(field):
    result = {}
    for at,val in field.items():
        for i,axis in enumerate(AXES):
            accumulate(result,add(at, axis),val[i])
            accumulate(result,at,-val[i])
    return clean(result)


def monomials(degree):
    return [(a,b,degree-a-b) for a in range(degree+1) for b in range(degree-a+1)]


def modrank(matrix,p):
    a = np.array(matrix,dtype=np.int64)%p
    r = 0
    for col in range(a.shape[1]):
        nz = np.flatnonzero(a[r:,col])
        if len(nz)==0:
            continue
        at = r+int(nz[0])
        a[[at,r]] = a[[r,at]]
        a[r] = a[r]*pow(int(a[r,col]),-1,p)%p
        a[r+1:] = (a[r+1:] - a[r+1:,col,None]*a[r])%p
        r += 1
        if r==len(a):
            break
    return r


def jet(degree,p):
    m,other = monomials(degree),monomials(degree+1)
    a = np.zeros((len(m)+3*len(other),6*len(m)),dtype=int)
    for c,(i,j) in enumerate(PAIRS):
        for l,h in enumerate(m):
            col = c*len(m)+l
            if i==j:
                a[l,col] = 1
            for left,right in ([(i,j)] if i==j else [(i,j),(j,i)]):
                row = len(m)+right*len(other)+other.index(add(h,AXES[left]))
                a[row,col] = 1
    rank = modrank(a,p)
    assert rank==min(a.shape)
    return dict(degree=degree,rows=a.shape[0],columns=a.shape[1],rank=rank,nullity=a.shape[1]-rank)


def symbol(k):
    d = np.exp(1j*k)-1
    # A batch of 3x3 matrices C(d).
    c = np.einsum("...a,aij->...ij",d,np.stack([cross(x) for x in AXES]))
    images = []
    for i,j in PAIRS:
        seed = np.zeros((3,3))
        seed[i,j] = seed[j,i] = 1
        double = c@seed@c.swapaxes(-2,-1)
        schouten = 2*double - np.trace(double,axis1=-2,axis2=-1)[...,None,None]*AXES
        images.append(pack(c@schouten))
    return np.stack(images,axis=-1)*np.sqrt(WEIGHTS)


def finite_modes(p,stencils):
    L = p["box"]
    scale = math.sqrt(p["U"]*p["K"])/2
    counts = np.zeros(7,dtype=int)
    min_live = math.inf
    max_dead = 0.
    for a in range(L):
        grid = np.array([(a,b,c) for b in range(L) for c in range(L)])
        momenta = grid*(2*np.pi/L)
        matrices = symbol(momenta)
        np.testing.assert_allclose(matrices+matrices.swapaxes(-2,-1),0.,atol=7e-14)
        s = np.linalg.svd(matrices,compute_uv=False)
        d = np.exp(1j*momenta)-1
        t = np.sum(abs(d)**2,axis=1)
        analytic = np.sqrt(2*t*(t*t+abs(np.sum(d*d,axis=1))**2))
        np.testing.assert_allclose(s[:,0],analytic,atol=2e-13)
        np.testing.assert_allclose(s[:,1],analytic,atol=2e-13)
        ranks = np.sum(s>1e-9,axis=1)
        counts += np.bincount(ranks,minlength=7)
        min_live = min(min_live,float(s[ranks==2,1].min()))
        max_dead = max(max_dead,float(np.max(s[:,2])))
    rows = []
    for n in p["modes"]:
        k = np.array(n)*(2*np.pi/L)
        direct = np.stack([sum(pack(val)*np.exp(1j*np.dot(k,at)) for at,val in st.items())
                           for st in stencils],axis=1)*np.sqrt(WEIGHTS)
        np.testing.assert_allclose(direct,symbol(k),atol=2e-13)
        u,s,_ = np.linalg.svd(direct)
        r = np.count_nonzero(s>1e-9)
        assert r==2
        live = u[:,:r]
        omega = scale*s[:r]
        kick = direct[:,NAMES.index(p["kick"])]
        components = live.conj().T@kick
        response = live@(np.cos(p["hold_time"]*omega)*components)
        row = dict(n=n,omega_high_low=omega.tolist(),omega_over_norm_k_cubed=(omega/np.linalg.norm(k)**3).tolist(),
                   max_m1=p["K"]*s[0]**2/4,initial_xy_real_imag=[kick[3].real,kick[3].imag],
                   delayed_xy_real_imag=[response[3].real,response[3].imag])
        rows.append(row)
    return dict(rank_counts=counts.tolist(),lowest_nonzero_singular_value=min_live,
                maximum_third_singular_value=max_dead,rows=rows)


def charged_packet(p):
    e = {ORIGIN:np.diag([1,-1,0])}
    charge = divergence(e)
    norm = lambda rec: sum(int(np.sum(t*t)) for t in rec.values())
    energy = p["U"]*norm(e)/2 + p["partner_V"]*norm(charge)/2
    k = np.array(p["probe_wave"])*2*np.pi/p["box"]
    phase = p["probe_phase_pi"]*np.pi
    def at_probe(R):
        return p["probe_amplitude"]*sum(v[0]*np.sin(np.dot(k,add(R,h))+phase) for h,v in charge.items())
    rows = []
    for step in p["translations"]:
        shift = dict((h,-v) for h,v in e.items())
        for h,v in e.items():
            accumulate(shift,add(h,step),v)
        dn = divergence(shift)
        final = charge.copy()
        for h,v in dn.items():
            accumulate(final,h,v)
        moved = {add(h,step):v for h,v in charge.items()}
        assert set(clean(final))==set(moved)
        for h,v in moved.items():
            np.testing.assert_array_equal(final[h],v)
        rows.append(dict(step=step,changed_charge_sites=len(dn),
                         positive_work=at_probe(step)-at_probe(ORIGIN),
                         negative_work=at_probe(ORIGIN)-at_probe(step)))
    return dict(source_sites=[dict(r=[int(i) for i in r],n=v.tolist()) for r,v in sorted(charge.items())],
                zero_probe_energy=energy,probe_initial=at_probe(ORIGIN),moves=rows)


def calculate():
    p = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    stencils = templates()
    ops = []
    for label,st in zip(NAMES,stencils):
        assert not divergence(st)
        assert all((v.T==v).all() and np.trace(v)==0 for v in st.values())
        ops.append(dict(seed=label,sites=len(st),
                        independent_unit_moves=sum(int(sum(abs(v[i,j]) for i,j in PAIRS)) for v in st.values()),
                        energy_from_zero=p["U"]/2*sum(int(np.sum(v*v)) for v in st.values())))
    points = sorted(set().union(*(set(st) for st in stencils)))
    coeff = np.array([[st.get(h,np.zeros((3,3),int))[i,j] for st in stencils] for h in points for i,j in PAIRS])
    st_rank = modrank(coeff,p["prime"])
    assert st_rank==5
    modes = finite_modes(p,stencils)
    assert modes["rank_counts"]==[1,0,p["box"]**3-1,0,0,0,0]
    return dict(jet_certificates=[jet(i,p["prime"]) for i in range(4)],template_rank=st_rank,
                elementary_gates=ops,box=modes,charged_packet=charged_packet(p))


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    elif isinstance(a,(int,float)):
        assert math.isclose(a,b,abs_tol=2e-11,rel_tol=3e-11),(a,b)
    else:
        assert a==b


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    answer=calculate()
    target=HERE/"results.json"
    if args.check:
        compare(answer,json.loads(target.read_text(encoding="utf-8")))
        print("3528 verified: integer Cotton updates, exact jet ranks, periodic spectrum and mobile source records")
    else:
        target.write_text(json.dumps(answer,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
