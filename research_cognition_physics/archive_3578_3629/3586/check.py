"""Node and plaquette propagation with weighted cancellation of endpoint differences."""
import json
import sys
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
OUTPUT="results.json"


def compute(cfg):
    a=json.loads((HERE/cfg["equilibrium"]).read_bytes())["selected_spacing_in_s"]
    omega=np.sqrt(np.e)
    refs=a*np.array([[1.,0.],[.5,np.sqrt(3)/2],[-.5,np.sqrt(3)/2]])
    def geom(eta):
        edges=refs*np.exp([eta,-eta])
        s=np.linalg.norm(edges,axis=1)
        gamma=s*np.exp((1-s*s)/2)
        lam=np.prod(gamma)/(omega*gamma)
        weights=gamma**2
        v=lam**2
        constant=np.prod(v)/(np.prod(gamma)/omega)**2
        return edges,gamma,lam,constant
    def assemble(eta,phi):
        d,g,lam,constant=geom(eta)
        v=lam**2
        z1,z2=np.exp(1j*np.array(phi))
        b=g*np.array([z1-1,z2-1,z2/z1-1])
        c=np.array([[lam[0],-lam[1],lam[2]*z1],
            [-lam[0]*z2,lam[1]*z1,-lam[2]*z1]])
        assert np.linalg.norm(c@b)<1.e-14
        nf=np.vdot(b,b).real
        f2,u=np.linalg.eigh(c@c.conj().T)
        expected=nf*constant
        np.testing.assert_allclose(np.prod(f2),expected,atol=2.e-14)
        # Build the original first-order gate, retaining all six physical roles.
        h=np.zeros((6,6),complex)
        h[1:4,0]=b
        h[4:,1:4]=c
        h+=h.conj().T.copy()
        vals,vec=np.linalg.eigh(h+np.eye(6)*cfg["carrier_energy"])
        positive=np.sqrt(np.concatenate(([nf],np.maximum(f2,0.))))
        np.testing.assert_allclose(vals-cfg["carrier_energy"],np.sort(np.r_[positive,-positive]),atol=2e-8)
        return nf,f2,h,vals,vec
    out={}
    for eta in cfg["prestrains"]:
        d,g,lam,constant=geom(eta)
        v=lam**2
        node_metric=d.T@(g[:,None]**2*d)
        face_ratio=constant/(2*sum(v))
        out[str(eta)]=dict(node_shape=node_metric.tolist(),
             face_speeds_over_node=np.sqrt(face_ratio),sigma_squared_product_factor=constant,
             face_diagonal=sum(v))
    eta=cfg["held_strain"]
    d,g,lam,constant=geom(eta)
    phi=cfg["material_phases"]
    nf,f2,h,vals,vec=assemble(eta,phi)
    # Compare derivative from the complete six-role gate to the one-sector identity.
    step=1.e-5
    def measured(x):
        n,y,hx,_,_=assemble(x,phi)
        _,_,lx,cx=geom(x)
        return np.array([n,y[0],sum(lx*lx),cx]),hx
    plus,hp=measured(eta+step)
    minus,hm=measured(eta-step)
    dn,dy,ds,dc=(plus-minus)/(2*step)
    s0=sum(lam**2)
    predicted=(dc*nf+constant*dn-2*ds*f2[0])/(2*(s0-f2[0]))
    force=-predicted/(2*np.sqrt(f2[0]))
    j=np.argmin(abs(vals-(cfg["carrier_energy"]+np.sqrt(f2[0]))))
    direct=-(vec[:,j].conj()@((hp-hm)/(2*step))@vec[:,j]).real
    np.testing.assert_allclose(force,direct,atol=2e-9)
    # Read two components of the group velocity on fixed actual laboratory axes.
    def frequencies(k):
        n,ys,_,_,_=assemble(eta,d[:2]@k)
        return np.sqrt([n,ys[0]])
    k=np.linalg.solve(d[:2],phi)
    vel=np.array([(frequencies(k+step*e)-frequencies(k-step*e))/(2*step)
                  for e in np.eye(2)]).T
    sine=(vel[0,0]*vel[1,1]-vel[0,1]*vel[1,0])/np.prod(np.linalg.norm(vel,axis=1))
    assert abs(sine)<1e-8
    for phases in ([.13,.44],[2.9,-1.1],[.6,-.72],[-1.2,-2.6]):
        assemble(eta,phases)
    return dict(regions=out,held=dict(node_frequency=np.sqrt(nf),face_low_frequency=np.sqrt(f2[0]),
          face_high_frequency=np.sqrt(f2[1]),face_force_predicted_by_node_band=force,
          directly_measured_face_force=direct,node_and_face_group_velocities=vel.tolist(),
          group_angle_sine=sine))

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
