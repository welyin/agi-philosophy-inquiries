"""Source work of collective retuning after a single changed link."""
import json
import sys
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
OUTPUT="independent_results.json"


def compute(_cfg):
    nx,ny=8,6
    n=nx*ny
    area=n*np.sqrt(3)/2
    unit=np.array([[1.,0.],[.5,np.sqrt(3)/2],[-.5,np.sqrt(3)/2]])
    displacements=np.tile(unit,(n,1))
    b=np.zeros((3*n,n))
    dual=np.zeros((3*n,2*n))
    weights=np.ones(3*n)
    def idx(i,j):
        return i%nx+nx*(j%ny)
    for j in range(ny):
        for i in range(nx):
            for d,(di,dj) in enumerate(((1,0),(0,1),(-1,1))):
                row=3*idx(i,j)+d
                b[row,idx(i,j)]=-1
                b[row,idx(i+di,j+dj)]=1
                up,down=(((i,j),(i,j-1)),((i,j),(i-1,j)),((i-1,j),(i-1,j)))[d]
                dual[row,2*idx(*up)]=-1
                dual[row,2*idx(*down)+1]=1
                if d==0 and i%2==0:
                    weights[row]=.25
    row=3*idx(0,1)  # one horizontal low-amplitude link
    def stiffness(w):
        grad=b[:,1:]
        xi=np.linalg.solve(grad.T@(w[:,None]*grad),-grad.T@(w[:,None]*displacements))
        field=displacements+grad@xi
        return field.T@(w[:,None]*field)/area,field
    p,field=stiffness(weights)
    det=np.linalg.det(p)
    scale=np.sqrt(2*det)
    weight_derivative=.5*field[row]@np.linalg.solve(p,field[row])/area
    def new_gain(dw):
        w=weights.copy()
        w[row]+=dw
        tensor,_=stiffness(w)
        return np.sqrt(2*np.linalg.det(tensor))
    h=1e-5
    check=(np.log(new_gain(h))-np.log(new_gain(-h)))/(2*h)
    np.testing.assert_allclose(check,weight_derivative,atol=3e-9)
    step=.1
    updated=weights.copy()
    updated[row]+=step
    new_scale=new_gain(step)
    face=dual.T@((1/updated)[:,None]*dual)
    eigen=np.linalg.eigvalsh(face)
    ref=np.sqrt(eigen[-1])
    old_energy=scale*ref
    gain_work=ref*(new_scale-scale)
    vals0=np.linalg.eigvalsh(scale**2*face)
    vals1=np.linalg.eigvalsh(new_scale**2*face)
    direct=np.sqrt(vals1[-1])-np.sqrt(vals0[-1])
    np.testing.assert_allclose(gain_work,direct,atol=1e-12)
    return dict(original_determinant=det,original_common_kappa=scale,
          local_static_derivative_log_gain=weight_derivative,changed_one_link_by=step,
          recalibrated_common_kappa=new_scale,held_gain_during_first_change=scale,
          old_gain_excitation_energy_after_link_change=old_energy,
          controller_work_for_recalibration=direct,relative_spectral_dilation=new_scale/scale)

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
