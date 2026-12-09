"""Primal and dual periodic cell problems for the actual triangular graph."""
import json
import sys
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
OUTPUT="results.json"


def cell_tensor(incidence, displacements, weights, area):
    # Column zero is a gauge choice for the periodic potential.
    b=incidence[:,1:]
    corrector=np.linalg.solve(b.T@(weights[:,None]*b),-b.T@(weights[:,None]*displacements))
    response=displacements+b@corrector
    return response.T@(weights[:,None]*response)/area


def solve(a,nx,ny,pattern):
    axes=a*np.array([[1.,0.],[.5,np.sqrt(3)/2]])
    area=nx*ny*abs(np.linalg.det(axes))
    shifts=[(1,0),(0,1),(-1,1)]
    def index(x,y):
        return x%nx+nx*(y%ny)
    def pos(x,y):
        point=np.array([x,y])@axes
        if pattern=="moved_positions":
            point+=a*np.array([.11*np.sin(2*np.pi*y/ny)+.06*np.cos(2*np.pi*x/nx),
                               .13*np.cos(2*np.pi*(x/nx+y/ny))])
        return point
    def center(x,y,lower):
        return (pos(x+1,y)+pos(x,y+1)+(pos(x+1,y+1) if lower else pos(x,y)))/3
    num=nx*ny
    primal=np.zeros((3*num,num))
    dual=np.zeros((3*num,2*num))
    dn=np.zeros((3*num,2))
    df=np.zeros_like(dn)
    w=np.empty(3*num)
    for y in range(ny):
        for x in range(nx):
            # Adjacent up, down triangles of each edge with unwrapped positions.
            face_pairs=[((x,y),(x,y-1)),((x,y),(x-1,y)),((x-1,y),(x-1,y))]
            for j,((dx,dy),(up,down)) in enumerate(zip(shifts,face_pairs)):
                row=3*index(x,y)+j
                dn[row]=pos(x+dx,y+dy)-pos(x,y)
                rr=dn[row]@dn[row]
                w[row]=rr*np.exp(1-rr)
                if pattern in ("row_weights","column_weights"):
                    coord=y if pattern=="row_weights" else x
                    w[row]=.25 if j==0 and coord%2==0 else 1.
                primal[row,index(x,y)]=-1
                primal[row,index(x+dx,y+dy)]=1
                dual[row,2*index(*up)]=-1
                dual[row,2*index(*down)+1]=1
                df[row]=center(*down,True)-center(*up,False)
    pn=cell_tensor(primal,dn,w,area)
    pf=cell_tensor(dual,df,1/w,area)
    np.testing.assert_allclose(pf,pn/np.linalg.det(pn),atol=1e-12)
    face_mass=0.
    for incident in dual.T:
        weights=w[incident!=0]
        assert len(weights)==3
        total=weights[0]*weights[1]+weights[1]*weights[2]+weights[2]*weights[0]
        face_mass+=1/(2*total)
    speed_sq_ratio=num/(np.linalg.det(pn)*face_mass)
    return dict(primal_stiffness=pn.tolist(),dual_stiffness=pf.tolist(),
        node_count=num,face_mass_sum=face_mass,primal_determinant=np.linalg.det(pn),
        face_over_node_speed=np.sqrt(speed_sq_ratio),
        max_duality_error=float(np.max(abs(pf-pn/np.linalg.det(pn)))))


def compute(cfg):
    a=json.loads((HERE/cfg["equilibrium"]).read_bytes())["selected_spacing_in_s"]
    nx,ny=cfg["period_nodes"]
    result={kind:solve(a,nx,ny,kind) for kind in
            ("uniform","moved_positions","row_weights","column_weights")}
    w=.625
    d=.75**2/(4*(1+w))
    np.testing.assert_allclose(result["row_weights"]["primal_determinant"],1+2*w)
    np.testing.assert_allclose(result["column_weights"]["primal_determinant"],1+2*(w-d))
    assert abs(result["row_weights"]["face_mass_sum"]-result["column_weights"]["face_mass_sum"])<1e-11
    return result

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
