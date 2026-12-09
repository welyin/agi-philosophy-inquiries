"""Weak-field magnetic spectrum of the same charged, oriented square-cell hopping."""
import json
import sys
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
OUTPUT="results.json"


def compute(c):
    a=json.loads((HERE/c["equilibrium"]).read_bytes())["selected_spacing_in_s"]
    r=a*np.exp([c["strain"],-c["strain"]])
    gx,gy=r*np.exp((1-r*r)/2)
    cells={}
    for q in c["magnetic_periods"]:
        phi=2*np.pi/q
        tx=np.roll(np.eye(q),1,axis=1)
        ty=np.diag(np.exp(1j*phi*np.arange(q)))
        np.testing.assert_allclose(tx@ty-np.exp(1j*phi)*ty@tx,0,atol=1e-14)
        dx=gx*(tx-np.eye(q))
        dy=gy*(ty-np.eye(q))
        k=np.block([[dx,-dy.conj().T],[dy,dx.conj().T]])
        levels=np.sqrt(np.maximum(np.linalg.eigvalsh(k.conj().T@k)[:5],0))
        scaled=levels/np.sqrt(2*phi*gx*gy)
        cells[str(q)]=dict(minimal_positive_offsets=levels.tolist(),scaled=scaled.tolist(),
                  first_doublet_center_over_reference=np.mean(scaled[1:3]),
                  second_doublet_center_over_reference=np.mean(scaled[3:5])/np.sqrt(2),
                  nominal_zero_positive_in_units_of_flux=levels[0]/phi)
    q_e=1.602176634e-19
    h=6.62607015e-34/(2*np.pi)
    k=np.sqrt(2*h*q_e*c["illustrative_field_tesla"])/q_e*1e3
    ratio=1+np.sqrt(2)
    v1,v2=c["jiang_line_velocity_million_m_s"]
    dv=c["jiang_reported_width_million_m_s"]
    return dict(gx=gx,gy=gy,magnetic_cells=cells,ideal_T2_over_T1=ratio,
                ratio_inferred_from_two_fitted_slopes=ratio*v2/v1,
                T2_excess_over_T1_calibrated_fraction=v2/v1-1,
                ratio_at_opposing_one_reported_width=[ratio*(v2-dv)/(v1+dv),ratio*(v2+dv)/(v1-dv)],
                fitted_curves_meV_at_field=dict(T1=k*v1*1e6,
                   T2_using_only_T1=k*v1*1e6*ratio,T2_from_its_reported_fit=k*v2*1e6*ratio))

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
