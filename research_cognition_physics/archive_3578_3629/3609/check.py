import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def compute(cfg):
    inertia=np.array(cfg["inertias"])
    gap=cfg["radial_gap"]; coupling=cfg["radial_exchange"]
    M=cfg["angular_sector"]; steps=np.array(cfg["momentum_steps"])
    bits=np.array([[0,0],[0,1],[1,0],[1,1]])
    sectors=M-bits@steps
    sign=np.array([1,-1,-1,1])
    def matrix(s,stretch):
        return np.diag(s*s/(2*inertia*np.exp(2*stretch))+[0,gap])+np.array([[0,-coupling],[-coupling,0]])
    def ground(s,stretch):
        return np.linalg.eigvalsh(matrix(s,stretch))[0]
    levels=np.array([ground(s,0) for s in sectors])
    energy_cross=sign@levels
    duration=np.pi/abs(energy_cross)
    force=[]
    for s in sectors:
        _,vec=np.linalg.eigh(matrix(s,0))
        force.append((abs(vec[:,0])**2)@(s*s/inertia))
    step=1e-5
    numerical=-sign@np.array([(ground(s,step)-ground(s,-step))/(2*step) for s in sectors])
    np.testing.assert_allclose(numerical,sign@force)
    def negativity(rho):
        pt=rho.reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4)
        return -np.sum(np.minimum(np.linalg.eigvalsh(pt),0))
    init=np.array([1,0],complex)
    spinors=[]; source_work=[]; residual=[]
    for s in sectors:
        op=matrix(s,0)
        val,vec=np.linalg.eigh(op)
        final=vec@(np.exp(-1j*duration*val)*(vec.conj().T@init))
        spinors.append(final)
        eoff=np.diag(op)
        source_work.append(float(abs(final[1])**2*(eoff[1]-eoff[0])))
        residual.append(abs(final[1])**2)
    spinors=np.array(spinors)
    # A and B single-body energies add only local phases; choose the corresponding rotating readout.
    rho=spinors@spinors.conj().T/4
    # Lab-axis invariant preparations: embed each relative bit string with actual frame angular momentum.
    raw=rho*(sectors[:,None]==sectors[None,:])
    np.testing.assert_allclose(np.trace(raw),1)
    dressed=np.exp(-1j*levels*duration)/2
    ideal=np.outer(dressed,dressed.conj())
    return dict(frame_sectors=sectors.tolist(),frame_calibration_energies=levels.tolist(),
                relative_spectroscopic_second_difference=energy_cross,ground_cross_force=sign@force,
                negative_force_difference_check=numerical,phase_pi_time=duration,
                sudden_pulse_radial_excitation_by_branch=residual,sudden_work_per_branch=source_work,
                relative_negativity_if_ground_returned=negativity(ideal),
                common_pulse_relative_negativity_tracing_shape=negativity(rho),
                individual_matter_negativity_after_tracing_whole_frame=negativity(raw),
                relative_state_purity=np.trace(rho@rho).real)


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
