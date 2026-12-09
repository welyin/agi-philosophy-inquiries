import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def patch(cfg,phi,lam,full_frame=False):
    n=cfg["square_side"]
    domain=range(n+1) if full_frame else range(1,n)
    pts=[(i,j) for j in domain for i in domain]
    indices={p:i for i,p in enumerate(pts)}
    count=len(pts)
    kinetic=np.zeros((count,count),complex)
    area=np.zeros_like(kinetic)
    adjacency=np.zeros_like(kinetic)
    seen=set()
    def site(p):
        v=np.zeros(count,complex)
        if p in indices:
            v[indices[p]]=1
        return v
    def phase(a,b):
        ax,ay=np.array(a)-n/2
        bx,by=np.array(b)-n/2
        return np.exp(1j*phi*(ax*by-ay*bx))
    for i in range(n):
        for j in range(n):
            a,b,c,d=(i,j),(i+1,j),(i,j+1),(i+1,j+1)
            for tri in ((a,b,d),(a,d,c)):
                for l in range(3):
                    p,q,r=tri[l],tri[(l+1)%3],tri[(l+2)%3]
                    u=phase(p,q)*site(q)-site(p)
                    v=phase(p,r)*site(r)-site(p)
                    kinetic+=cfg["bond_stiffness"]/2*np.outer(u.conj(),u)
                    cross=np.outer(u.conj(),v)
                    area+=(cross-cross.conj().T)/(12j)
                    key=tuple(sorted((p,q)))
                    if key not in seen and p in indices and q in indices:
                        adjacency[indices[p],indices[q]]=phase(p,q)
                        adjacency[indices[q],indices[p]]=phase(p,q).conjugate()
                        seen.add(key)
    if full_frame:
        return kinetic+lam*area,adjacency,indices
    np.testing.assert_allclose(area,-np.sin(phi)*adjacency/6,atol=1e-13)
    j=cfg["bond_stiffness"]
    np.testing.assert_allclose(kinetic,j*(6*np.eye(count)-adjacency),atol=1e-12)
    return kinetic+lam*area,adjacency,indices

def compute(cfg):
    j=cfg["bond_stiffness"]
    physical=cfg["fixture_coefficient_for_direct_sample"]
    cal,_,sites=patch(cfg,0,physical,full_frame=True)
    side=cfg["square_side"]
    a,b=cfg["calibration_slopes"]
    measured=[]
    for sign in (1,-1):
        probe=np.array([a*(j-side/2)+1j*sign*b*(i-side/2) for i,j in sites])
        norm_squared=np.vdot(probe,probe).real
        probe/=np.sqrt(norm_squared)
        measured.append(np.vdot(probe,cal@probe).real)
    lam=(measured[1]-measured[0])*norm_squared/(2*side**2*a*b)
    np.testing.assert_allclose(lam,physical,atol=1e-13)
    assert abs(lam)<3*j
    spectra=[]
    for phi in cfg["fluxes"]:
        hp,ap,ix=patch(cfg,phi,physical)
        hm,am,_=patch(cfg,-phi,physical)
        ep,em=[np.linalg.eigvalsh(h) for h in (hp,hm)]
        vals=np.linalg.eigvalsh(ap)[::-1]
        ratio=lam*np.sin(phi)/(6*j)
        np.testing.assert_allclose(ep-em,ratio*(ep+em-12*j),atol=1e-12)
        np.testing.assert_allclose(ep-em,-lam*np.sin(phi)*vals/3,atol=1e-12)
        spectra.append(dict(flux=phi,low_plus=ep[0],low_minus=em[0],top_plus=ep[-1],
                            top_minus=em[-1],ratio=ratio,max_prediction_error=max(abs(ep-em+lam*np.sin(phi)*vals/3))))
    phi=cfg["fluxes"][-1]
    hp,a,ix=patch(cfg,phi,physical)
    hm,_,_=patch(cfg,-phi,physical)
    n=len(ix); eye=np.eye(n)
    x=np.array([[0,1],[1,0]])
    y=np.array([[0,-1j],[1j,0]])
    bare=-cfg["support_gap"]*np.kron(x,eye)/2
    coupled=np.block([[hp,np.zeros_like(hp)],[np.zeros_like(hm),hm]])
    full=bare+coupled
    u=np.zeros(n,complex)
    for p in cfg["coherent_sites"]:u[ix[tuple(p)]]=1/np.sqrt(2)
    state=np.kron([1,1],u)/np.sqrt(2)
    obs_y=np.kron(y,eye)
    slope=np.vdot(state,1j*(full@obs_y-obs_y@full)@state).real
    pred=-lam*np.sin(phi)*np.vdot(u,a@u).real/3
    np.testing.assert_allclose(slope,pred,atol=1e-13)
    energies,states=np.linalg.eigh(full)
    rows=[]
    for t in cfg["windows"]:
        v=states@(np.exp(-1j*energies*t)*(states.conj().T@state))
        change=lambda op: (np.vdot(v,op@v)-np.vdot(state,op@state)).real
        matter=change(coupled); mechanical=change(bare)
        np.testing.assert_allclose(matter+mechanical,0,atol=2e-12)
        rows.append(dict(time=t,support_y=np.vdot(v,obs_y@v).real,mechanical_gain=mechanical,
                         conditional_matter_energy_change=matter))
    return dict(clamped_probe_energies=measured,inferred_coefficient=lam,spectra=spectra,initial_support_slope=slope,from_zero_field_shear=pred,windows=rows)

def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for x, y in zip(actual, saved):
            compare(x, y)
    else:
        np.testing.assert_allclose(actual, saved, rtol=2e-7, atol=1e-8)


if __name__ == "__main__":
    result = compute(json.loads((HERE / "inputs.json").read_bytes()))
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
