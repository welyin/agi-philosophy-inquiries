"""Angular Weyl reconstruction with phase-resolved screens and one held-out ray."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def tensor_basis():
    base = [np.diag([1.,-1.,0.])/np.sqrt(2), np.diag([1.,1.,-2.])/np.sqrt(6)]
    for i,j in [(0,1),(1,2),(2,0)]:
        out = np.zeros((3,3))
        out[i,j] = out[j,i] = 1/np.sqrt(2)
        base.append(out)
    return np.array(base)


def row(z, base):
    if np.isinf(z):
        # Known phase convention at the south pole.
        m = np.array([-1.,1j,0.])/np.sqrt(2)
    else:
        m = np.array([1-z*z,1j*(1+z*z),-2*z])/(np.sqrt(2)*(1+abs(z)**2))
    assert np.isclose(np.dot(m,m),0)
    assert np.isclose(np.vdot(m,m),1)
    return np.einsum("i,aij,j->a",m,base,m)


def metric_inventory():
    eta = np.diag([-1.,1.,1.,1.])
    eye = np.eye(4)
    c = .001
    def perturb(point):
        _,x,y,_ = point
        q = -2*c*x**3/3
        return np.diag([0.,q,q,q-2*c*x*y*y])

    def geometry(point):
        step = .08
        second = np.zeros((4,4,4,4))
        for i,j in np.ndindex(4,4):
            u,v = step*eye[i], step*eye[j]
            second[:,:,i,j] = (perturb(point+u+v)-perturb(point+u-v)
                               -perturb(point-u+v)+perturb(point-u-v))/(4*step**2)
        riemann = np.empty_like(second)
        for a,b,cidx,d in np.ndindex(4,4,4,4):
            riemann[a,b,cidx,d] = (second[a,d,b,cidx]+second[b,cidx,a,d]
                                   -second[a,cidx,b,d]-second[b,d,a,cidx])/2
        ricci = np.einsum("ac,abcd->bd",eta,riemann)
        schouten = (ricci-eta*np.sum(eta*ricci)/6)/2
        weyl = (riemann-np.einsum("ac,bd->abcd",eta,schouten)
                +np.einsum("ad,bc->abcd",eta,schouten)
                +np.einsum("bc,ad->abcd",eta,schouten)
                -np.einsum("bd,ac->abcd",eta,schouten))
        current = eta@(weyl[:,0,1,0]+weyl[:,2,1,2])
        return ricci,weyl,current

    def optic(weyl,direction,sign):
        ray = eye[0]+sign*eye[direction]
        axes = [i for i in (1,2,3) if i!=direction]
        screen = np.einsum("abcd,b,d->ac",weyl,ray,ray)[np.ix_(axes,axes)]
        return np.array([screen[0,0]-screen[1,1], 2*screen[0,1]])

    middle = np.array([.03,.22,.31,-.11])
    ricci,weyl,current = geometry(middle)
    assert np.allclose(current,[0.,0.,c*middle[2],0.])
    invisible = max(np.linalg.norm(optic(weyl,i,j)) for i in (1,2) for j in (-1,1))
    assert invisible < 1e-14
    assert np.linalg.norm(optic(weyl,3,1)) > c*middle[2]
    flux = 0.
    changes = []
    for axis in range(4):
        high,_,jp = geometry(middle+.5*eye[axis])
        low,_,jm = geometry(middle-.5*eye[axis])
        flux += jp[axis]-jm[axis]
        changes.append(high-low)
    delta_ricci = changes[1][0,0]+changes[1][2,2]-changes[0][0,1]-changes[2][1,2]
    assert abs(flux-c) < 1e-13 and abs(delta_ricci-2*c) < 1e-13
    return dict(c=c, closed_unit_box_flux=round(float(flux),12),
                ricci_curl=round(float(delta_ricci),12),
                first_four_shear_max=round(float(invisible),12),
                z_ray_signed_screen_at_test_point=np.round(optic(weyl,3,1),12).tolist())


def run():
    base = tensor_basis()
    assert np.allclose(np.einsum("aij,bij->ab",base,base),np.eye(5))
    # +x,-x,+y,-y,+z,-z in stereographic coordinates.
    matrix = np.array([row(z,base) for z in [1.,-1.,1j,-1j,0.,np.inf]])
    hidden = np.array([0.,0.,1.+0.4j,0.,0.])
    assert np.linalg.matrix_rank(matrix[:4]) == 4
    assert max(abs(matrix[:4] @ hidden)) < 1e-14
    assert abs((matrix@hidden)[4]) > .5
    spectrum = np.linalg.svd(matrix[:5],compute_uv=False)
    clustered = np.array([row(z,base) for z in [0.,.05,.10,.15,.20]])
    small = np.linalg.svd(clustered,compute_uv=False)
    assert spectrum[-1] > .1 and small[-1] < 1e-4
    trial = np.array([.31+.21j,-.5+.3j,.9-.23j,-.4-.7j,.6+.13j])
    observations = matrix @ trial
    inferred = np.linalg.solve(matrix[:5],observations[:5])
    assert np.linalg.norm(inferred-trial) < 1e-13
    assert np.isclose(matrix[5]@inferred,observations[5])
    dual = matrix @ (np.exp(.82j)*trial)
    assert np.allclose(abs(dual),abs(observations))
    # Target task can need fewer rays if its linear functional annihilates the kernel.
    projection = np.linalg.pinv(matrix[:4]) @ matrix[:4]
    exy = np.array([0,0,1,0,0])
    eyz = np.array([0,0,0,1,0])
    assert np.isclose(np.linalg.norm(exy @ (np.eye(5)-projection)),1)
    assert np.linalg.norm(eyz @ (np.eye(5)-projection)) < 1e-13
    return dict(metric_test=metric_inventory(),
                axis_five_singular_values=np.round(spectrum,10).tolist(),
                axis_five_noise_gain=round(float(1/spectrum[-1]),8),
                clustered_five_singular_values=np.round(small,10).tolist(),
                clustered_five_noise_gain=round(float(1/small[-1]),5),
                hidden_tensor_Frobenius_norm=round(float(np.linalg.norm(hidden)),9),
                hidden_first_four_max=round(float(max(abs(matrix[:4]@hidden))),12),
                hidden_fifth=[round(float((matrix@hidden)[4].real),9),
                              round(float((matrix@hidden)[4].imag),9)],
                heldout_south_ray=[round(float(observations[5].real),9),
                                   round(float(observations[5].imag),9)],
                unsigned_duality_change_in_Q=round(float(np.linalg.norm(trial*(np.exp(.82j)-1))),10))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    encoded = json.dumps(run(),indent=2)+"\n"
    path = HERE/"independent_results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8"))!=json.loads(encoded):
            raise SystemExit("stored result differs")
    else:
        path.write_text(encoded,encoding="utf-8")
    print("2659 independent PASS",hashlib.sha256(encoded.encode()).hexdigest()[:12])
