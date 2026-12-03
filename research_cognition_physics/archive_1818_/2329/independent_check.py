"""Sidereal polarization identifiability at the actual Hanford interferometer."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIDEREAL_SECONDS = 86164.0905
H1_X = np.array([-.22389266154,.79983062746,.55690487831])
H1_Y = np.array([-.91397818574,.02609403989,-.40492342125])


def verify(x, y):
    np.testing.assert_allclose(x,y,atol=2e-11,rtol=2e-11)


def number(x):
    y=round(float(x),9)
    return y if y else 0.


def source_tensors():
    ra=np.deg2rad(15*(5+34/60+31.973/3600))
    dec=np.deg2rad(22+52.061/3600)
    n=np.array([np.cos(dec)*np.cos(ra),np.cos(dec)*np.sin(ra),np.sin(dec)])
    p=np.array([-np.sin(ra),np.cos(ra),0.])
    q=np.cross(n,p)
    def sym(a,b):
        return np.outer(a,b)+np.outer(b,a)
    basis=[np.outer(p,p)-np.outer(q,q),sym(p,q),sym(p,n),sym(q,n),
           np.outer(p,p)+np.outer(q,q),np.outer(n,n)]
    verify(basis[4]+basis[5],np.eye(3))
    return np.array(basis)


def antenna(angles,tensors):
    # Input Greenwich sidereal angle; compare demodulated signals after barycentring.
    x=H1_X/np.linalg.norm(H1_X)
    y=H1_Y/np.linalg.norm(H1_Y)
    d=(np.outer(x,x)-np.outer(y,y))/2
    rows=[]
    for angle in angles:
        co,si=np.cos(angle),np.sin(angle)
        rot=np.array([[co,-si,0],[si,co,0],[0,0,1]])
        rows.append(np.einsum("ij,kij->k",rot@d@rot.T,tensors))
    rows=np.array(rows)
    verify(rows[:,4]+rows[:,5],0.)
    return rows


def gram_summary(rows):
    sv=np.linalg.svd(rows[:,:5]/np.sqrt(len(rows)),compute_uv=False)
    return {"singular_values_per_root_window":list(map(number,sv)),
            "condition_number":float(f"{sv[0]/sv[-1]:.8g}")}


def calculate():
    basis=source_tensors()
    angles=np.arange(5)*2*np.pi/5
    full=antenna(angles,basis)
    short=antenna(np.linspace(0,3600*2*np.pi/SIDEREAL_SECONDS,5),basis)
    # Explicit harmonic decomposition also certifies any five distinct centers.
    def harmonic(theta):
        return np.column_stack([np.ones_like(theta),np.cos(theta),np.sin(theta),
                                np.cos(2*theta),np.sin(2*theta)])
    coeff=np.linalg.solve(harmonic(angles),full[:,:5])
    ref_angles=np.arange(255)*2*np.pi/255
    fine=antenna(ref_angles,basis)
    verify(harmonic(ref_angles)@coeff,fine[:,:5])
    assert np.linalg.matrix_rank(coeff)==5
    # Six equal-width heterodyned box averages. Integration is exact for these harmonics.
    centers=np.arange(6)*2*np.pi/6
    width=600*2*np.pi/SIDEREAL_SECONDS
    multipliers=np.sinc(width*np.array([0,1,1,2,2])/(2*np.pi))
    rows=(harmonic(centers)*multipliers)@coeff
    alt=(-1.)**np.arange(6)
    verify(alt@rows,0.)
    assert np.linalg.matrix_rank(rows[:5])==5
    injected=np.array([.7+.2j,-.13+.4j,.11-.12j,.09+.17j,-.06-.15j])
    d=rows@injected
    fit=np.linalg.solve(rows[:5],d[:5])
    verify(fit,injected)
    verify(rows[-1]@fit,d[-1])
    # A smoothly time-varying vector envelope exactly hides in H1 at every instant.
    extra=np.column_stack([fine[:,3],-fine[:,2]])
    verify(np.sum(fine[:,2:4]*extra,axis=1),0.)
    assert np.max(np.linalg.norm(extra,axis=1))>.25
    return {"round":2329,"geometry":"H1, Crab J2000 direction, long-wavelength equal-arm readout",
            "published_O1_J0534_plus_2200":{"searched_hz":59.33,
              "limit_units":1e-26,"order":"scalar, vector, tensor",
              "with_source_orientation_95_percent":[1.74,1.69,2.99],
              "without_source_orientation_95_percent":[3.36,3.50,3.77],
              "source":"Abbott et al., PRL 120, 031104; supplementary Tables II and III"},
            "geometry_examples_no_O1_strain":{"five_spread_sidereal_centers":gram_summary(full),
              "five_centers_within_one_hour_start_GMST_zero":gram_summary(short),
              "six_center_window_seconds":600,
              "sixth_noiseless_test_value":[number(d[-1].real),number(d[-1].imag)],
              "alternating_mean_after_adding_001_third_sidereal_harmonic":
                 number(np.vdot(alt,d+.01*alt).real/6),
              "invisible_varying_vector_max_norm":number(np.linalg.norm(extra,axis=1).max()),
              "dimensionless_2pi_fL_over_c":number(2*np.pi*59.33*4000/299792458),
              "data_samples_analyzed":0}}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    data=(json.dumps(calculate(),indent=2,allow_nan=False)+"\n").encode("utf-8")
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        if data!=path.read_bytes():
            raise SystemExit("2329 independent replay mismatch")
    else:
        with path.open("xb") as out:
            out.write(data)
    print("2329 independent",hashlib.sha256(data).hexdigest()[:12])
