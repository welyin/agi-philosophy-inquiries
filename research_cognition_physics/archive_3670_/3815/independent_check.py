"""Partner coherence and conserved angular momentum for the charged comparator."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
def read(p):
    return json.loads(p.read_text(encoding="utf8"))

def calculate():
    cfg=read(HERE/"independent_inputs.json")
    d=cfg["active_transfer_hbar"]
    n=cfg["reference_prepared_m_bins"]
    guard=cfg["unused_edge_bins_each_side"]
    total=n+2*guard
    assert guard>=d
    phase=cfg["angle_mixture_first_moment"]
    psi=np.zeros(total)
    psi[guard:guard+n]=math.sqrt(2/(n+1))*np.sin(np.pi*np.arange(1,n+1)/(n+1))
    assert abs(psi@psi-1)<1e-12
    m=np.arange(total)-total//2
    def spin_mix(angles,weights):
        rho=np.zeros((total,total),complex)
        for x,w in zip(angles,weights):
            live=psi*np.exp(-1j*m*x)
            rho+=w*np.outer(live,live.conj())
        return rho
    models=[spin_mix([math.acos(phase)/d,-math.acos(phase)/d],[.5,.5]),
            spin_mix([0,np.pi/d],[(1+phase)/2,(1-phase)/2])]
    # Basis labels are active-forward, active-backward and idle. Only exchange
    # angular-momentum matched basis pairs; untouched completion at both edges.
    dest=np.arange(3*total)
    for i in range(d,total):
        j=total+i-d
        dest[i],dest[j]=j,i
    assert np.array_equal(dest[dest],np.arange(3*total))
    axial=(np.repeat([0,d,0],total)+np.tile(m,3))
    assert np.array_equal(axial,axial[dest])
    def overlap(rho,j,k):
        block=np.zeros((3*total,3*total),complex)
        block[j*total:(j+1)*total,k*total:(k+1)*total]=rho
        transformed=block[np.ix_(dest,dest)].reshape(3,total,3,total)
        reduced=np.einsum("imjm->ij",transformed)
        output_label=[1,0,2]
        return reduced[output_label[j],output_label[k]]
    rows=[]
    for rho in models:
        mean=float(overlap(rho,0,2).real)
        held=float(overlap(rho,0,1).real)
        assert abs(mean-np.trace(rho,offset=d))<1e-12
        assert abs(held-np.trace(rho,offset=2*d))<1e-12
        assert held+1e-12>=2*mean**2-1
        rows.append({"forward_vs_idle":round(mean,10),"opposite_transfers":round(held,10)})
    assert abs(rows[0]["forward_vs_idle"]-rows[1]["forward_vs_idle"])<1e-10
    assert np.allclose(np.diag(models[0]),np.diag(models[1]))
    tol=cfg["assumed_absolute_signed_correlation_error"]
    gap=rows[1]["opposite_transfers"]-rows[0]["opposite_transfers"]-2*tol
    shaft=read(HERE/cfg["shaft"])["shaft"]
    sigma=shaft["rms_thermal_angle_rad"]
    gaussian=[math.exp(-.5*(k*sigma)**2) for k in (d,2*d)]
    def max_real(k,bins):
        return math.cos(math.pi/(math.ceil(bins/k)+1))
    threshold=.99
    bins=next(i for i in range(1,1000) if max_real(2*d,i)>=threshold)
    return {"models":rows,"common_diagonal_mean_m_squared":round(float(psi**2 @ (m*m)),8),
            "signed_interference_gap_after_errors":round(gap,8),
            "all_preparations_lower_bound_from_calibration":round(2*rows[0]["forward_vs_idle"]**2-1,8),
            "min_consecutive_occupied_band_width_for_opposite_coherence_0_99_necessary":bins,
            "existing_localized_shaft_angle_rms_rad":sigma,
            "harmonic_stage_gaussian_factors_for_2_and_4":gaussian,
            "free_kinetic_frequency_shift_rms_2hbar_Hz":round(d*shaft["thermal_rotational_doppler_rms_Hz"],5),
            "scope":"model figures; active branches need a charged excitation and a coherent independent analyzer"}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    result=calculate()
    path=HERE/"independent_results.json"
    if p.parse_args().check:
        assert read(path)==result
    else:
        with path.open("x",encoding="utf8",newline="\n") as out:
            out.write(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(result))
