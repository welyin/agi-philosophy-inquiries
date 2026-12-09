"""Elasticity of a triangular net of mobile nodes and occupied three-orbital bonds."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
PAR = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
WIDTH = PAR["orbital_width"]
EXCHANGE = PAR["local_role_exchange"]
DELTA = PAR["p_detuning"]
MASS = PAR["node_mass"]
A = math.sqrt(2) * WIDTH


def hopping(r):
    return EXCHANGE * (r / A) * np.exp(-0.5 * (r / A) ** 2)


def bond(r):
    t = hopping(r)
    tp = t * (1 / r - r / A**2)
    tpp = t * ((1 / r - r / A**2)**2 - 1 / r**2 - 1 / A**2)
    gap = np.hypot(DELTA, 2*t)
    return ((DELTA-gap)/2, -2*t*tp/gap,
            -2*t*tpp/gap - 2*DELTA**2*tp**2/gap**3)


def three_state(d):
    r = np.linalg.norm(d)
    tx, ty = hopping(r)*d/r
    return np.array([[0., tx, ty], [tx, DELTA, 0.], [ty, 0., DELTA]])


def overlap_check():
    nodes, weights = np.polynomial.hermite.hermgauss(20)
    x, y = np.meshgrid(nodes, nodes)
    w2 = np.outer(weights, weights) / np.pi
    rows = []
    for d in (np.array([.55, .72]), np.array([-.70, .38])):
        # Product of the two orbitals is centered halfway between the nodes.
        common = EXCHANGE * math.exp(-np.dot(d, d)/(4*WIDTH**2))
        amp = common * np.array([np.sum(w2*math.sqrt(2)*(u-dj/(2*WIDTH)))
                                 for u, dj in zip((x,y),d)])
        target = -three_state(d)[0,1:]
        assert np.max(abs(amp-target)) < 2e-13
        rows.append(dict(displacement=d.tolist(), signed_overlaps=amp.tolist()))
    return rows


def frequencies(k_abs, angle, stiffness):
    th = math.radians(angle)
    unit = np.array([math.cos(th), math.sin(th)])
    normals = np.array([[math.cos(math.radians(a)),math.sin(math.radians(a))]
                        for a in PAR["three_neighbor_axes_degrees"]])
    weights = 2 * (1 - np.cos(k_abs*A*(normals @ unit)))
    matrix = normals.T @ (weights[:,None]*normals)
    dvals, vecs = np.linalg.eigh(matrix)
    values = []
    for i, parallel in enumerate(dvals):
        values.append(dict(adiabatic_frequency=math.sqrt(stiffness*parallel/MASS),
                           longitudinal_weight=float((vecs[:,i] @ unit)**2)))
    return dict(wavenumber=k_abs,angle_degrees=angle,transverse_like=values[0],longitudinal_like=values[1])


def sheet(radius, dark):
    labels=[(i,j) for i in range(-radius,radius+1) for j in range(-radius,radius+1)
            if abs(i+j)<=radius]
    indices={pair:i for i,pair in enumerate(labels)}
    pos=A*np.array([[i+j/2, math.sqrt(3)*j/2] for i,j in labels])
    dark_labels=tuple(tuple(row) for row in PAR["dark_edge_axial_coordinates"])
    cut=tuple(indices[p] for p in dark_labels)
    edges=[]
    for (i,j), n in indices.items():
        for delta_i,delta_j in ((1,0),(0,1),(-1,1)):
            p=indices.get((i+delta_i,j+delta_j))
            if p is not None and (not dark or (n,p)!=cut):
                edges.append((n,p))
    return indices,pos,edges


def forces_and_hessian(pos, edges):
    grad=np.zeros_like(pos)
    hessian=np.zeros((pos.size,pos.size))
    energy=0.
    for i,j in edges:
        d=pos[j]-pos[i]
        r=np.linalg.norm(d)
        axis=d/r
        value,deriv,second=bond(r)
        energy+=value
        grad[i]-=deriv*axis
        grad[j]+=deriv*axis
        proj=np.outer(axis,axis)
        block=second*proj+(deriv/r)*(np.eye(2)-proj)
        si,sj=slice(2*i,2*i+2),slice(2*j,2*j+2)
        hessian[si,si]+=block
        hessian[sj,sj]+=block
        hessian[si,sj]-=block
        hessian[sj,si]-=block
    return energy,grad,hessian


def finite_sample(dark):
    radius=PAR["hexagon_radius_in_edges"]
    labels,reference,edges=sheet(radius,dark)
    left,right=labels[-radius,0],labels[radius,0]
    bottom,top=labels[0,-radius],labels[0,radius]
    free=np.ones(reference.shape,bool)
    free[[left,right],:]=False
    reduced=np.ix_(free.ravel(),free.ravel())
    baseline,_,h0=forces_and_hessian(reference,edges)
    spectrum=np.linalg.eigvalsh(h0)
    assert np.sum(abs(spectrum)<1e-10)==3 and spectrum[3]>0
    rows=[]

    def solve(extension):
        pos=reference.copy()
        pos[right,0]+=extension
        for iteration in range(12):
            energy,grad,hess=forces_and_hessian(pos,edges)
            if np.max(abs(grad[free]))<3e-14:
                break
            pos[free]-=np.linalg.solve(hess[reduced],grad[free])
        else:
            raise ValueError("unbalanced free sites")
        assert np.linalg.norm(grad[left]+grad[right])<3e-12
        assert abs(grad[right,1])<3e-12
        return dict(extension=extension,excess_energy=energy-baseline,
                    right_external_holding_force=float(grad[right,0]),
                    left_external_holding_force=float(grad[left,0]),
                    diagonal_span_change=float(np.linalg.norm(pos[top]-pos[bottom])-2*radius*A),
                    lowest_constrained_hessian=float(np.linalg.eigvalsh(hess[reduced])[0]))

    for extension in PAR["grip_extensions"]:
        row=solve(extension)
        halfstep=2e-5
        e1=solve(extension+halfstep)["excess_energy"]
        e2=solve(extension-halfstep)["excess_energy"]
        assert abs((e1-e2)/(2*halfstep)-row["right_external_holding_force"])<2e-9
        rows.append(row)
    tangent=solve(.00002)["right_external_holding_force"]-solve(-.00002)["right_external_holding_force"]
    return dict(sites=len(reference),lower_bonds=len(edges),dark_partners=int(dark),
                zero_load_energy_including_dark=baseline+int(dark)*DELTA,
                free_sheet_zero_modes=3,smallest_positive_free_hessian=float(spectrum[3]),
                force_per_extension=tangent/.00004,loads=rows)


def calculate():
    e,_,stiffness=bond(A)
    dark_gap=DELTA-e
    gap=2*dark_gap-DELTA
    t=hopping(A)
    lam=math.sqrt(3)*stiffness/4
    density=MASS/(math.sqrt(3)*A**2/2)
    step=.0004*A
    finite_curvature=sum(np.linalg.eigvalsh(three_state(np.array([A+d,0.])))[0]*w
                         for d,w in ((step,1),(0,-2),(-step,1)))/step**2
    assert abs(finite_curvature-stiffness)<2e-6
    return dict(inputs=PAR,overlap_integrals=overlap_check(),bond=dict(equilibrium_length=A,
                hopping_at_equilibrium=t,lower_energy=e,upper_minus_lower=gap,dark_minus_lower=dark_gap,
                radial_stiffness=stiffness),
                elasticity=dict(lame_lambda=lam,lame_mu=lam,areal_density=density,
                    sound_T=math.sqrt(lam/density),sound_L=math.sqrt(3*lam/density)),
                waves=[frequencies(k,angle,stiffness) for k,angle in PAR["wave_tests"]],
                finite_hexagon={k:finite_sample(dark) for k,dark in (("all_lower",False),("one_dark",True))})


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    elif isinstance(a,str):
        assert a==b
    else:
        assert math.isclose(a,b,rel_tol=3e-8,abs_tol=1e-10),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    dest=HERE/"results.json"
    result=calculate()
    if parser.parse_args().check:
        compare(result,json.loads(dest.read_text(encoding="utf8")))
        print("3563 overlap, stiffness, sound, transmitted forces and work verified")
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
