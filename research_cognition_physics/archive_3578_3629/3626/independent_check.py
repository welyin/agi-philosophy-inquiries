import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def compute():
    wave=16105796.82
    time=0.050128
    gz=8.72
    tidal=-2.582e-6
    rot=-1.142e-3
    scale=wave*time**2
    slopes=scale*np.array([tidal,-rot**2])
    sd_phase=np.array([1.5e-4,7.4e-5])
    widths=sd_phase/abs(slopes)
    sigma=widths[0]
    # A single latent centroid coordinate is used for both forces.
    cov=np.outer(slopes,slopes)*sigma**2
    full=np.sqrt(np.ones(2)@cov@np.ones(2))
    antialigned=np.sqrt(np.array([1.,-1.])@cov@np.array([1.,-1.]))
    local=scale*gz
    probes=[]
    for omega in (rot,-rot,0.,2*rot):
        # Includes known signed launch displacement (m) and a retained unknown intercept.
        x=tidal-omega**2
        probes.append(dict(omega_rad_s=omega,phase_change_per_mm=scale*x*.001,
                           equivalent_eta_per_mm=x*.001/gz))
    design=np.array([[gz,tidal-o**2] for o in (rot,-rot)])
    assert np.linalg.matrix_rank(design)==1
    independent=np.array([[gz,tidal-o**2] for o in (rot,0.)])
    assert np.linalg.matrix_rank(independent)==2
    return dict(scale_per_eta=local,phase_slopes_per_m=slopes.tolist(),
                centroid_widths_mm=(1e3*widths).tolist(),covariance_rad2=cov.tolist(),
                correlated_common_centroid_sd=full,independent_rss=np.linalg.norm(sd_phase),
                opposite_sign_contrast_sd=antialigned,shared_systematic_eta_sd=full/local,
                imaging_sd_to_common_ratio=.16/full,controlled_spin_tests=probes)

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
    result = compute()
    output = HERE / "independent_results.json"
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
