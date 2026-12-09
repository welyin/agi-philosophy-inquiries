"""Resolved internal energy left by a clamped strain pulse in the intact material."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"


def compute(cfg):
    parent=json.loads((HERE/cfg["parent_inputs"]).read_bytes())
    old=json.loads((HERE/cfg["equilibrium"]).read_bytes())
    s=old["selected_spacing_in_s"]
    delta=parent["detuning"]
    count=parent["reference_count"]
    z=parent["ports"]
    omega=np.sqrt(np.e)
    theta=2*np.pi*np.arange(z)/z
    axes=np.array([np.cos(theta),np.sin(theta)])
    def star(x, mode):
        strain=np.diag(np.exp([x,x if mode=="bulk" else -x]))
        r=s*np.linalg.norm(strain @ axes,axis=0)
        h=np.diag([0.]+[float(delta)]*z)
        h[1:,0]=omega*r*np.exp(-r*r/2)
        h[0,1:]=h[1:,0]
        return h+np.eye(z+1)*np.sum(omega*np.exp(-count*r*r/2))
    energy, basis=np.linalg.eigh(star(0,"bulk"))
    ground=basis[:,0]
    gap=energy[-1]-energy[0]
    dark=energy[1]-energy[0]
    gprime=omega*np.exp(-s*s/2)*(1-s*s)
    probs=(1+delta/gap)/2
    strengths={"bulk":(z*(s*gprime)**2*(delta/gap)**2,0.),
               "shear":(0.,z*(s*gprime)**2*probs/2)}
    half=cfg["small_step"]
    out={}
    for mode,(wb,wd) in strengths.items():
        v=(star(half,mode)-star(-half,mode))/(2*half)
        amplitudes=basis.T @ v @ ground
        np.testing.assert_allclose([abs(amplitudes[-1])**2,
            np.linalg.norm(amplitudes[1:-1])**2],[wb,wd],atol=1e-9)
        eq=old["predicted_curvatures"]["isotropic" if mode=="bulk" else "area_preserving"]
        shift=2*wb/gap+2*wd/dark
        hi=(star(half,mode)+star(-half,mode)-2*star(0,mode))/half**2
        direct=ground @ hi @ ground
        np.testing.assert_allclose(direct-eq,shift,atol=2e-5)
        tests={}
        for x in cfg["amplitudes"]:
            h=star(x,mode)
            new_e, new_basis=np.linalg.eigh(h)
            for name,t in (("half_bright",np.pi/gap),("full_bright",2*np.pi/gap),
                           ("half_dark",np.pi/dark)):
                after=new_basis @ (np.exp(-1j*new_e*t)*(new_basis.T@ground))
                p=np.abs(basis.T@after)**2
                deposited=gap*p[-1]+np.dot(energy[1:-1]-energy[0],p[1:-1])
                expected=4*(wb*np.sin(gap*t/2)**2/gap+wd*np.sin(dark*t/2)**2/dark)
                measured=deposited/x**2
                if x==min(cfg["amplitudes"]):
                    assert abs(measured-expected)<2.e-5
                tests[f"{name}_strain_{x}"]=dict(work=deposited,normalized_work=measured,
                    predicted_weak_work=expected,bright_probability=p[-1],dark_probability=sum(p[1:-1]))
        out[mode]=dict(bright_strength=wb,dark_strength=wd,relaxed_curvature=eq,
                       fixed_partner_curvature=direct,relaxation_reduction=shift,windows=tests)
    return dict(bright_frequency=gap,dark_frequency=dark,gap_ratio=gap/dark,modes=out)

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
