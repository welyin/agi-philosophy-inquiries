"""Sea contribution from all signed internal levels, with physical unit-link currents."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def ordered_markers(mass,v,g,omega):
    p=np.ix_(g,g,g)
    x,y,z=[(v*np.sin(t))**2 for t in p]
    e=np.sqrt(mass**2+x+y+z)
    jy2=v*v-y
    operator_eps=float(np.mean(jy2*(1-y/e**2)/(8*e**3)))
    compact_eps=float(np.mean((2*v*v-y)/(24*e**3)))
    operator_b=float(np.mean(jy2*(v*v-x)*(1-5*x*y/e**4)/(8*e**3)))
    compact_b=float(np.mean((2*v**4-v*v*(x+y)-x*y)/(24*e**3)))
    contact=float(np.mean(y/(2*e)))
    param=float(np.mean(jy2*(1-y/e**2)/(2*e)))
    finite_frequency=float(np.mean(jy2*(1-y/e**2)/(2*e*(4*e**2-omega**2))))
    assert max(abs(operator_eps-compact_eps),abs(operator_b-compact_b))<5e-8
    assert abs(contact-param)<1e-8
    return {"mass":mass,"one_signed_internal_mode_electric":compact_eps,
            "one_signed_internal_mode_magnetic":compact_b,
            "squared_gauge_speed_if_only_this_mass":compact_b/compact_eps,
            "strict_positive_velocity_deficit":v*v*compact_eps-compact_b,
            "seagull":contact,"uniform_paramagnetic_magnitude":param,
            "uniform_minus_K_over_omega_squared":finite_frequency}


def q_spectrum(m,v,g,q):
    x,y,z=np.ix_(g,g,g)
    xm=v*np.sin(x-q/2)
    xp=v*np.sin(x+q/2)
    fy=v*np.sin(y)
    fz=v*np.sin(z)
    em=np.sqrt(m*m+xm*xm+fy*fy+fz*fz)
    ep=np.sqrt(m*m+xp*xp+fy*fy+fz*fz)
    d=ep+em
    traces=(v*np.cos(y))**2*(1+(m*m+xm*xp-fy*fy+fz*fz)/(em*ep))/4
    return d,2*traces/d


def finite_modes(masses,v,g,rows,q):
    channels=[q_spectrum(m,v,g,q) for m in masses]
    # Each mass comes with its positive and negative signed internal chain eigenvalues.
    kstatic=2*sum(row["seagull"]-np.mean(s) for row,(_,s) in zip(rows,channels))
    def kernel(w):
        return kstatic-2*sum(np.mean(s*w*w/(d*d-w*w)) for d,s in channels)
    lo,hi=0.,2*min(masses)*.98
    assert kernel(lo)>0>kernel(hi)
    for _ in range(43):
        half=(lo+hi)/2
        if kernel(half)>0:
            lo=half
        else:
            hi=half
    root=(lo+hi)/2
    return {"q":q,"static_K_over_qhat_squared":kstatic/(2*math.sin(q/2))**2,
            "conditional_transverse_root":root,"conditional_phase_speed":root/q,
            "derivative_minus_dK_domega_squared":2*sum(float(np.mean(s*d*d/(d*d-root*root)**2)) for d,s in channels)}


def marker_test(m,v):
    # Independent direct matrices in the eight-site spatial cell at an oblique momentum.
    gs=[np.zeros((8,8)) for _ in range(3)]
    par=np.diag([(-1)**s.bit_count() for s in range(8)])
    for s in range(8):
        for i in range(3):
            gs[i][s,s^(1<<i)]=(-1)**((s&((1<<i)-1)).bit_count())
    p=np.array([.21,-.33,.17])
    q=.28
    def bands(x):
        h=sum(v*math.sin(t)*gm for t,gm in zip(x,gs))+m*par
        return np.linalg.eigh(h)
    left=p-np.array([q/2,0,0])
    right=p+np.array([q/2,0,0])
    el,ul=bands(left)
    er,ur=bands(right)
    j=v*math.cos(p[1])*gs[1]
    direct=np.linalg.norm(ul[:,el<0].T@j@ur[:,er>0])**2/8
    a,b=v*np.sin(left),v*np.sin(right)
    expected=(v*math.cos(p[1]))**2*(1+(m*m+np.dot(a,b)-2*a[1]*b[1])/
                                      (math.hypot(m,np.linalg.norm(a))*math.hypot(m,np.linalg.norm(b))))/4
    assert abs(direct-expected)<1e-13
    return float(direct)


def run(cfg):
    v=2*cfg["spatial_hopping"]
    ms=[2*cfg["internal_open_chain_hopping"]*math.cos(r*math.pi/5) for r in (1,2)]
    grids={}
    for size in cfg["meshes"]:
        nodes=(np.arange(size)+.5)*math.pi/size-math.pi/2
        rows=[ordered_markers(m,v,nodes,cfg["uniform_subthreshold_real_frequency"]) for m in ms]
        electric=2*sum(r["one_signed_internal_mode_electric"] for r in rows)
        mag=2*sum(r["one_signed_internal_mode_magnetic"] for r in rows)
        grids[str(size)]={"by_mass_heavy_light":rows,"full_sea_electric":electric,"full_sea_magnetic":mag,
                          "full_sea_gauge_squared_speed":mag/electric,
                          "squared_speed_over_matter":mag/(electric*v*v),
                          "subthreshold_uniform_minus_K_over_omega_squared":2*sum(
                              r["uniform_minus_K_over_omega_squared"] for r in rows),
                          "finite_q":[finite_modes(ms,v,nodes,rows,q) for q in cfg["heldout_momenta"]]}
    return {"matter_squared_speed":v*v,"pair_thresholds_heavy_light":[2*m for m in ms],
            "uniform_clock_beat":ms[0]-ms[1],"direct_projector_markers":[marker_test(m,v) for m in ms],
            "grids":grids}


def near(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(near(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(near(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=3e-9,abs_tol=2e-12)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    res=run(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    out=HERE/"results.json"
    if args.check:
        assert near(res,json.loads(out.read_text(encoding="utf8")))
        print("3411 full occupied sea, contact cancellation and spectral roots OK")
    else:
        out.write_text(json.dumps(res,indent=2)+"\n",encoding="utf8")
