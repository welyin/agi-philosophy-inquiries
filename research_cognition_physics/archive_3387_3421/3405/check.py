"""Response of three interconverting directional orbitals sharing one compact link."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SINGLET = np.ones(3)/np.sqrt(3)
Q = np.eye(3)-np.ones((3,3))/3


def hoppings(a,b):
    return np.vstack([np.full(3,(a+2*b)/3), b+(a-b)*np.eye(3)])


def energy(T,u,spatial):
    gap = 1-2*(T[0,0]+sum(T[1:,0]))
    shifts = 2*np.dot(1-np.cos(spatial),T[1:])
    values, vecs = np.linalg.eigh(np.diag(gap+shifts)+u*Q)
    return np.arccosh(1+values/(2*T[0,0])), (SINGLET@vecs)**2


def stiffness(T,u,L):
    g = 2*np.pi*np.arange(L)/L
    field = np.stack(np.broadcast_arrays(*np.meshgrid(g,g,g,indexing="ij",sparse=True)),-1)
    # Invert the onsite rank-one term explicitly at each momentum.
    spatial_diag = 1+u-2*np.cos(field)@T[1:]
    sin2 = np.sin(field)**2
    out = np.zeros(2)
    for t in g:
        diag_inv = 1/(spatial_diag-2*T[0,0]*np.cos(t))
        coef = (u/3)/(1-(u/3)*diag_inv.sum(axis=-1))
        inv = coef[...,None,None]*diag_inv[...,None]*diag_inv[...,None,:]
        for label in range(3):
            inv[...,label,label] += diag_inv[...,label]
        # By trace cyclicity fix the x vertex in the middle for both planes.
        mx = (inv*T[1])@inv
        m2 = mx**2
        for pos,(j,factor) in enumerate([(0,np.sin(t)**2),(2,sin2[...,1])]):
            out[pos] += 8*np.sum(sin2[...,0]*factor*((m2@T[j])@T[j]))
    return out/L**4


def values(params):
    T = hoppings(params["strong"],params["weak"])
    rows = []
    for u in params["internal_gaps"]:
        slopes = []
        for L in params["momentum_grids"]:
            bt,bs = stiffness(T,u,L)
            slopes.append({"L":L,"beta_tx":float(bt),"beta_xy":float(bs),
                           "gauge_v_squared":float(bs/bt)})
        E0,_=energy(T,u,[0,0,0])
        diagonal,_=energy(T,u,[.35,.35,.35])
        axial,weights=energy(T,u,[.55,0,0])
        inferred_u=2*T[0,0]*(np.cosh(E0[1])-np.cosh(E0[0]))
        assert math.isclose(inferred_u,u,rel_tol=1e-12)
        rows.append({"internal_gap":u,"m_s":E0[0],"m_d":E0[1],"diagonal_energy":diagonal[0],
                     "axis_energy":axial[0],"axis_singlet_weight":weights[0],
                     "matter_rest_E2_slope":E0[0]/np.sinh(E0[0]),
                     "u_inferred_from_masses":inferred_u,"gauge_integrals":slopes})
    assert np.ptp([r["diagonal_energy"] for r in rows])<1e-13
    matching = []
    target = rows[0]["matter_rest_E2_slope"]
    for L in params["matching_grids"]:
        lo,hi = .20,1.
        e_low,b_low = stiffness(T,lo,L)
        e_high,b_high = stiffness(T,hi,L)
        assert b_low/e_low < target < b_high/e_high
        for _ in range(19):
            u=(lo+hi)/2
            bt,bs=stiffness(T,u,L)
            if bs/bt < target:
                lo=u
            else:
                hi=u
        u=(lo+hi)/2
        rest,_=energy(T,u,[0,0,0])
        held,_=energy(T,u,[.55,0,0])
        dark_factor=rest[1]/np.sinh(rest[1])/T[0,0]
        dark_slopes=[params["weak"]*dark_factor,
                     (2*params["strong"]+params["weak"])*dark_factor/3]
        matching.append({"grid":L,"apparent_root":u,"grid_bracket":[lo,hi],
                         "dark_axial_curvatures":dark_slopes,"axis_energies":held.tolist()})
    c=params["existence_example"]["time"]
    b=params["existence_example"]["weak"]
    a=3*c-2*b
    delta=1-8*c
    initial_upper=(2*a*a*b*b+b**4)/(delta**4*c*c*(a*a+2*b*b))
    m=math.acosh(1+delta/(2*c))
    assert initial_upper<m/math.sinh(m)<1
    return {"kinetic_inputs":T.tolist(),"model_results":rows,
            "finite_mesh_matching":matching,"strict_existence_example":
            {"strong":a,"weak":b,"time":c,"gap":delta,"uncoupled_gauge_upper":initial_upper,
             "singlet_rest_slope":m/math.sinh(m),"strong_conversion_gauge_limit":1}}



def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(x,b[k]) for k,x in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=8e-10,abs_tol=3e-13)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=values(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    path=HERE/"results.json"
    if args.check:
        assert same(data,json.loads(path.read_text(encoding="utf8")))
        print("3405 directional carrier bands and two independent gauge planes verified.")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
