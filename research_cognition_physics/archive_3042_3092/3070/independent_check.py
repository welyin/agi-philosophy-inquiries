"""Three-port positive cone, dark state, and phase-sensitive NV circular transport."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def triangle(r,phi,diagonal):
    z=np.exp(1j*phi)
    return np.array([[diagonal,r,r*np.conj(z)],[r,diagonal,r],[r*z,r,diagonal]],complex)


def state_at(H,psi,t):
    w,V=np.linalg.eigh(H)
    return V@(np.exp(-1j*w*t)*(V.conj().T@psi))


def run():
    dark=np.array([1,0,-1])/math.sqrt(2)
    witness=np.array([1,-1,1])/math.sqrt(3)
    positive_input=np.ones((3,3))/3
    out={}
    for r in (.75,1.):
        sectors={}
        for label,phase in (("0",0.),("pi",math.pi)):
            M=triangle(r,phase,1.)
            w=np.linalg.eigvalsh(M)
            for sites in itertools.combinations(range(3),2):
                pair=M[np.ix_(sites,sites)]
                assert min(np.linalg.eigvalsh(pair)) >= -1e-12
                if r==1:
                    assert min(np.linalg.eigvalsh(1/pair)) >= -1e-12
            E=float((dark@(M@dark)).real)
            np.testing.assert_allclose(M@dark,E*dark,atol=1e-14)
            output=M*positive_input
            witness_value=float((witness.conj()@output@witness).real)
            if label=="pi":
                assert min(w)<0 and witness_value<0
            sectors[label]={"three_eigenvalues":np.round(w,8).tolist(),
                            "normalized_input_output_witness":round(witness_value,9),
                            "middle_empty_stationary_state_energy":round(E,8)}
        out[str(r)]=sectors
    # H/hbar = (Omega/2) times the zero-diagonal unit-coupling triangle.
    rabi_freq_khz=500.
    Omega=2*np.pi*rabi_freq_khz*1e3
    t=4*np.pi/(3*np.sqrt(3)*Omega)
    start=np.array([0,1,0])
    direction={}
    for sign in (-1,1):
        H=triangle(Omega/2,sign*np.pi/2,0.)
        prob=abs(state_at(H,start,t))**2
        assert max(prob) > 1-1e-12
        direction[str(sign)]=np.round(prob,10).tolist()
    assert direction["1"]!=direction["-1"]
    # At phase 0 and pi, survival intensity cannot distinguish the baseline sign.
    for time in (0.,.2,.7,1.1,2.):
        ret=[abs(state_at(triangle(1.,p,0.),start,time)[1])**2 for p in (0.,np.pi)]
        assert abs(ret[0]-ret[1])<1e-13
    return {"round":3070,"three_port_schur":out,"phase_acceptance_boundary_at_r_0p75_rad":math.acos(22/27),
            "NV_source":"https://doi.org/10.1038/s41567-018-0231-8",
            "experimental_single_edge_Rabi_cycles_per_millisecond":rabi_freq_khz,
            "ideal_chiral_transfer_time_us":t*1e6,"ideal_populations_at_plus_minus_pi_over_two":direction,
            "ideal_coincident_beat_frequency_at_zero_phase_kHz":1.5*rabi_freq_khz,
            "paper_reported_approx_avoided_gaps_near_zero_and_pi_kHz":[20,100],
            "measured_absolute_energy_or_clock_rate_multiplier":False}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    verify=parser.parse_args().check
    result=run()
    path=HERE/"independent_results.json"
    if verify:
        if result!=json.loads(path.read_text(encoding="utf8")):
            raise SystemExit("Stored results differ.")
        print("3070 independent closed triangle verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
