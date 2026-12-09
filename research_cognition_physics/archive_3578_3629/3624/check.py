import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def compute(cfg):
    gap, v = cfg["gap"],cfg["coupling"]
    omega = cfg["bare_frequency"]
    x = np.array([[0,1],[1,0]],complex)
    y = np.array([[0,-1j],[1j,0]])
    h0 = np.diag([0.,gap])
    results = []
    for orientation in (1,-1):
        loops=[]
        for side in cfg["loop_sides"]:
            states=[]
            for u,w in ((-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5)):
                _,modes=np.linalg.eigh(h0+v*side*(u*x+orientation*w*y))
                states.append(modes[:,0])
            overlaps=[np.vdot(states[i],states[(i+1)%4]) for i in range(4)]
            product=np.prod(overlaps)
            loops.append(dict(side=side,phase=np.angle(product),visibility=abs(product),
                              inferred_curvature=np.angle(product)/side**2))
        measured=loops[-1]["inferred_curvature"]
        expected=2*orientation*v**2/gap**2
        assert abs(measured/expected-1)<1e-4
        runs=[]
        for mass in cfg["bare_masses"]:
            predicted=measured/(mass*(1-(omega/gap)**2))
            spectra=[]
            for size in cfg["cutoffs"]:
                ladder=np.diag(np.sqrt(np.arange(1,size)),1)
                ax=np.kron(ladder,np.eye(size))
                ay=np.kron(np.eye(size),ladder)
                qx,qy=ax+ax.T,ay+ay.T
                mech=omega*(ax.T@ax+ay.T@ay)
                h=np.kron(mech,np.eye(2))+np.kron(np.eye(size**2),h0)
                h=h+v*(np.kron(qx,x)+orientation*np.kron(qy,y))/np.sqrt(2*mass*omega)
                energy,basis=np.linalg.eigh(h)
                poles=[]
                for spin in (1,-1):
                    probe=np.kron((qx+1j*spin*qy)/np.sqrt(2),np.eye(2))
                    amplitudes=basis.conj().T@(probe@basis[:,0])
                    weight=abs(amplitudes)**2
                    ix=1+np.argmax(weight[1:])
                    poles.append(energy[ix]-energy[0])
                    assert weight[ix]/weight.sum()>.95
                spectra.append(poles)
            np.testing.assert_allclose(spectra[-1],spectra[0],rtol=0,atol=1e-8)
            observed=spectra[-1][0]-spectra[-1][1]
            assert abs(predicted/observed-1)<.06
            runs.append(dict(mass=mass,circular_frequencies=spectra[-1],signed_split=observed,
                             predicted_from_loop=predicted,relative_error=abs(predicted/observed-1)))
        assert runs[-1]["relative_error"]<runs[0]["relative_error"]
        results.append(dict(orientation=orientation,loop_readouts=loops,finite_oscillator=runs))
    return dict(cases=results)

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
