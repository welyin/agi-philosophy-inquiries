"""An actual node-link exchange, its shared active poles, and reversible strain work."""
import json
import sys
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
OUTPUT="results.json"


def compute(cfg):
    eq=json.loads((HERE/cfg["equilibrium"]).read_bytes())
    a=eq["selected_spacing_in_s"]
    dirs=np.array([[1.,0.],[.5,np.sqrt(3)/2],[-.5,np.sqrt(3)/2]])
    bias=cfg["carrier_energy"]
    def geometry(eta):
        edges=a*dirs*np.exp([eta,-eta])
        s=np.linalg.norm(edges,axis=1)
        gamma=s*np.exp((1-s*s)/2)
        return edges,gamma
    def symbol(eta,phase,detune=0.):
        _,gamma=geometry(eta)
        b=gamma*np.expm1(1j*phase)
        h=np.eye(4,dtype=complex)*bias
        h[1:,1:]+=np.eye(3)*detune
        h[1:,0]=b
        h[0,1:]=b.conj()
        return h,b
    eta=cfg["prestrain"]
    edges,gamma=geometry(eta)
    metric=edges.T@(gamma[:,None]**2*edges)
    tests={}
    for angle in cfg["angles_deg"]:
        v=np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))])
        phase=edges@v*cfg["wave_number"]
        h,b=symbol(eta,phase)
        vals,vec=np.linalg.eigh(h)
        sig=np.linalg.norm(b)
        active=abs(b[0])**2/sig**2
        np.testing.assert_allclose(vals,[bias-sig,bias,bias,bias+sig])
        np.testing.assert_allclose(abs(vec[[0,1],-1])**2,[.5,active/2])
        tt=np.pi/(2*sig)
        psi=vec @ (np.exp(-1j*tt*vals)*vec[0,:].conj())
        np.testing.assert_allclose(abs(psi[1:])**2,abs(b)**2/sig**2,atol=2e-13)
        tests[str(angle)]=dict(predicted_node_and_active_link_speed=np.sqrt(v@metric@v),
               finite_k_speed=sig/cfg["wave_number"],quarter_transfer_time=tt,
               original_horizontal_link_probability=abs(psi[1])**2,
               localized_oriented_channel_dark_fraction_at_this_k=1-active)
    # The material winding fixes the phase difference even as its physical length changes.
    fixed_phase=np.array([.7,-.12,-.82])
    assert abs(fixed_phase[1]-fixed_phase[0]-fixed_phase[2])<1.e-13
    h,b=symbol(eta,fixed_phase)
    values,basis=np.linalg.eigh(h)
    step=1.e-5
    hp,_=symbol(eta+step,fixed_phase)
    hm,_=symbol(eta-step,fixed_phase)
    force=-(basis[:,-1].conj()@((hp-hm)/(2*step))@basis[:,-1]).real
    _,gamma=geometry(eta)
    r=np.linalg.norm(edges,axis=1)
    dr=(edges[:,0]**2-edges[:,1]**2)/r
    dg=gamma*(1/r-r)*dr
    analytic=-np.sum(gamma*dg*abs(np.expm1(1j*fixed_phase))**2)/np.linalg.norm(b)
    np.testing.assert_allclose(force,analytic,rtol=2e-8)
    HD,b0=symbol(eta,fixed_phase,cfg["detuned_link_gap"])
    low=np.linalg.eigvalsh(HD)[0]-bias
    gap=cfg["detuned_link_gap"]
    np.testing.assert_allclose(low,(gap-np.sqrt(gap**2+4*np.linalg.norm(b0)**2))/2)
    return dict(metric=metric.tolist(),angle_tests=tests,
                uniform_prestrain_force_upper_band_excitation=force,
                lower_band_force=-force,lower_detuned_offset=low,
                active_linear_cone_if_exactly_resonant=True,
                energy_floor_in_one_excitation_sector=bias-np.sqrt(12))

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
