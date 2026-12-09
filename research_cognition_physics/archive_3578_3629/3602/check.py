import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def walk(commands):
    p=np.zeros(3)
    steps=[]; mids=[]
    for entry in commands:
        u=np.eye(3)[abs(entry)-1]*np.sign(entry)
        mids.append(p+u/2); steps.append(u); p+=u
    return p,np.array(steps),np.array(mids)

def form(k, steps, mids):
    return np.exp(-1j*(k@mids.T))@steps

def compute(spec):
    native=json.loads((HERE/spec["base_field"]).read_bytes())
    g=np.array(native["gamma"]); U=np.array(native["electric_coefficients"])
    cells=tuple(spec["cells"]); count=np.prod(cells); q=spec["charge"]
    mesh=np.stack(np.meshgrid(*[2*np.pi*np.fft.fftfreq(n) for n in cells],indexing="ij"),-1).reshape(-1,3)[1:]
    paths=[walk(p) for p in spec["paths"]]; desired=spec["elastic_scale"]*g**2
    # Sum the Gaussian variance in bounded blocks on the one registered large box.
    variances=np.zeros(len(paths))
    for start in range(0,len(mesh),8192):
        ks=mesh[start:start+8192]; b=2*g*np.sin(ks/2); w=np.linalg.norm(b,axis=1)
        u=b/w[:,None]
        for m,(_,steps,mids) in enumerate(paths):
            raw=form(ks,steps,mids)*np.sqrt(U)
            proj=raw-(raw*u).sum(axis=1)[:,None]*u
            variances[m]+=np.sum(np.sum(abs(proj)**2,axis=1)/w)/(2*count)
    np.testing.assert_allclose(variances[-2],variances[-1],rtol=1e-10)
    bare=np.r_[desired*np.exp(q**2*variances[:3]/2),spec["detour_hop"],-spec["detour_hop"]]
    def read(hops):
        weights=hops*np.exp(-q**2*variances/2)
        curvature=sum(a*np.outer(d,d) for a,(d,_,_) in zip(weights,paths))
        # Bound every unprojected form vector; assumes a finite spatial first moment.
        error_constant=np.sqrt(max(U))*sum(abs(a)*(np.linalg.norm(d)*np.linalg.norm(mids,axis=1).sum()
                                +np.linalg.norm(d)**3/2) for a,(d,steps,mids) in zip(weights,paths))
        rows=[]
        for j in spec["winding_orders"]:
            k=2*np.pi*j*np.array([1/cells[0],1/cells[1],0])
            b=2*g*np.sin(k/2); w=np.linalg.norm(b); u=b/w
            vertex=np.sqrt(U)*sum(a*np.expm1(1j*k@d)*form(k,steps,mids) for a,(d,steps,mids) in zip(weights,paths))
            leading=1j*np.sqrt(U)*(curvature@k)
            remainder=np.linalg.norm(vertex-leading)
            assert remainder<=error_constant*(k@k)+1e-14
            transverse=vertex-u*(u@vertex)
            rows.append(dict(winding=j,k_norm=np.linalg.norm(k),volume_scaled_probability_rate=q*q*np.vdot(transverse,transverse).real/(2*w),
                             exact_minus_leading_norm=remainder,uniform_bound=error_constant*(k@k)))
        powers=[np.log(rows[j+1]["volume_scaled_probability_rate"]/rows[j]["volume_scaled_probability_rate"])/
                np.log(rows[j+1]["k_norm"]/rows[j]["k_norm"]) for j in range(len(rows)-1)]
        return dict(elastic_hessian_half=curvature.tolist(),modes=rows,successive_powers=powers)
    matched=read(bare)
    perturbed=bare.copy(); perturbed[0]*=spec["x_hop_factor"]
    return dict(path_variances=variances.tolist(),bare_hops=bare.tolist(),matched=matched,mismatch=read(perturbed))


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
