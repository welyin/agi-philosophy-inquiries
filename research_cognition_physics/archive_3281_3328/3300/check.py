"""Static connected energy of two biased elementary exchanges in the harmonic vector-partner model."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def cross(d):
    x,y,z=d
    return np.array([[0,-z,y],[z,0,-x],[-y,x,0]])


def kelvin(x):
    return np.array([x[0,0],x[1,1],x[2,2],np.sqrt(2)*x[0,1],np.sqrt(2)*x[0,2],np.sqrt(2)*x[1,2]])


def matrix_relaxation(d,k1,k2):
    # Assemble all 9 elementary handovers plus the 6 charge-preserving double curls.
    c=cross(d)
    stiffness=np.zeros((6,6),dtype=complex)
    for i in range(3):
        for j in range(3):
            seed=np.zeros((3,3))
            seed[i,j]=1
            t=c@seed
            b=kelvin(t+t.T)
            strength=k1/4
            if (i,j)==(1,2):
                driven=b
            stiffness+=strength*np.outer(b,b.conj())
            if i<=j:
                seed[j,i]=1
                z=kelvin(c@seed@c.T)
                stiffness+=k2*(1 if i==j else .5)*np.outer(z,z.conj())
    coupling = k1*driven/4
    response = np.linalg.pinv(stiffness,hermitian=True)@coupling
    np.testing.assert_allclose(stiffness@response,coupling,rtol=1e-10,atol=3e-14)
    return float(k1/4-np.vdot(coupling,response).real)


def kernel(dx,dy,dz,k1,k2):
    # Squared norms of the transverse-longitudinal and transverse-transverse parts of the yz gate.
    q2=abs(dx)**2+abs(dy)**2+abs(dz)**2
    safe=np.where(q2>0,q2,1.)
    w2=abs(dx)**2+abs(dz)**2
    mixed=2*w2*abs(dz)**2/safe
    trans=2*w2+2*abs(dx)**2-mixed
    strength=k1/4
    induced=strength**2*(mixed/(k1*safe/2)+trans/(k1*safe+k2*safe**2))
    return strength-induced


def run(cfg):
    stored=json.loads((HERE/cfg["single_and_double_exchange_sources"]).read_bytes())
    k1=stored["K1_single_curl"]
    k2=stored["K2_double_curl"]
    assert stored["single_cosine_weight"]==.25 and stored["active_gate_ab"]==[1,2]
    strength=k1/4
    checks={}
    samples={}
    for size in cfg["periodic_lengths"]:
        d=np.expm1(2j*np.pi*np.fft.fftfreq(size))
        spec=kernel(d[:,None,None],d[None,:,None],d[None,None,:],k1,k2)
        assert spec.min()>-1e-13 and spec.max() <= strength+1e-13
        for idx in cfg["plane_wave_indices"]:
            inds=tuple(idx)
            direct=matrix_relaxation(d[np.array(idx)],k1,k2)
            assert abs(direct - spec[inds])<1e-12
        spatial=np.fft.ifftn(spec)
        assert abs(spatial.imag).max()<1e-13
        spatial=spatial.real
        checks[str(size)]=[round(float(spec[tuple(i)]),12) for i in cfg["plane_wave_indices"]]
        samples[str(size)]=[round(float(spatial[tuple(r)]),12) for r in cfg["separations"]]
    a,b=cfg["two_source_phases"]
    return {"stiffness_per_undifferentiated_gate":strength,
            "plane_wave_relaxed_stiffnesses":checks,"separation_cross_coefficients":samples,
            "largest_box_conditional_energy_per_pair":[round(a*b*v,12) for v in samples[str(size)]],
            "last_box_y_axis_magnitude_ratio_at_distance_4_over_8":
            round(abs(samples[str(size)][3]/samples[str(size)][4]),8)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    file=HERE/"results.json"
    result=run(json.loads((HERE/"inputs.json").read_bytes()))
    if parser.parse_args().check:
        assert result==json.loads(file.read_bytes())
        print("3300 direct constrained relaxation, exchange form factors and spatial interaction verified")
    else:
        file.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
