import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def compute(cfg):
    x=np.array([[0,1],[1,0]],complex); y=np.array([[0,-1j],[1j,0]]);z=np.diag([1,-1])
    base=[np.kron(z,np.eye(2)),np.kron(x,x),np.kron(x,y),np.kron(x,z)]
    out=[]
    for tilt in cfg["tilt_angles"]:
        A=base[:];A[3]=np.cos(tilt)*base[3]+np.sin(tilt)*base[0]
        eps=0.; balance=[]
        for j in range(4):
            np.testing.assert_allclose(A[j]@A[j],np.eye(4),atol=1e-13)
            for i in range(j):
                K=(A[i]+A[j])/2
                probs=np.linalg.eigvalsh(K.conj().T@K)
                balance.append([i,j,probs.min(),probs.max()])
                eps=max(eps,float(np.max(abs(probs-.5))))
        rho=2*(balance[3][2]-.5) # pair (0,3) in triangular order
        probes=[]
        for p in np.array(cfg["probe_momenta"]):
            h=np.r_[cfg["rest_energy"],np.sin(p)]
            H=sum(t*op for t,op in zip(h,A))
            val,state=np.linalg.eigh(H)
            E=val[-1]
            vec=state[:,-1]
            mean=np.array([np.vdot(vec,op@vec).real for op in A])
            speed=mean[1:]*np.cos(p)
            energy_bound=4*eps*sum(abs(h[i]*h[j]) for j in range(4) for i in range(j))
            component_bound=2*eps*(np.sum(abs(h))-abs(h))
            assert np.max(abs(mean*E-h)-component_bound)<1e-13
            assert abs(E**2-h@h)<=energy_bound+1e-13
            signed=np.sqrt(h@h+2*rho*h[0]*h[3])
            predicted=(h[0]+rho*h[3])/signed
            np.testing.assert_allclose([signed,predicted],[E,mean[0]])
            probes.append(dict(physical_wave_vector=p.tolist(),energy=E,clock=mean[0],velocity=speed.tolist(),
                             normalized_ball_squared=mean@mean,clock_from_pair_calibration=predicted,
                             squared_dispersion_error=E**2-h@h,allowed_error_bound=energy_bound))
        out.append(dict(tilt=tilt,pair_probability_extrema=balance,pair_deviation=eps,held_out=probes))
    return dict(cases=out)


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
