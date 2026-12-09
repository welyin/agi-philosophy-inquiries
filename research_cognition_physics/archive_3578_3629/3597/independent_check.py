"""Gauge-compatible momentum kicks; inclusive photon/recoil work and short-load bounds."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
SIZE=8
J=.2
ELECTRIC=1.
BOOST=np.array([np.pi/2,0.,0.])
FINITE_CHARGE=.6
SHORT_TIME=.025


def epsilon(p):
    return -2*J*np.cos(p).sum(axis=-1)


def calculate():
    s=json.loads((HERE.parent/"3578/results.json").read_text(encoding="utf8"))["selected_spacing_in_s"]
    gamma=s*np.exp((1-s*s)/2)
    k=2*np.pi*np.fft.fftfreq(SIZE)
    mesh=np.stack(np.meshgrid(k,k,k,indexing="ij"),axis=-1)
    directions=np.array([v for v in np.ndindex(SIZE,SIZE,SIZE) if v!=(0,0,0)])
    k=mesh[tuple(directions.T)]
    kh=2*np.sin(k/2)
    unit=kh/np.linalg.norm(kh,axis=1)[:,None]
    omega=gamma*np.linalg.norm(kh,axis=1)
    projector=np.eye(3)-unit[:,:,None]*unit[:,None,:]
    variance=(ELECTRIC*projector.diagonal(axis1=1,axis2=2)/(2*SIZE**3*omega[:,None])).sum(axis=0)
    assert np.ptp(variance)<1e-14
    def squared_vertex(p):
        current=2*J*np.sin(p-k/2)
        transverse=np.einsum("kij,kj->ki",projector,current)
        return ELECTRIC*np.sum(transverse**2,axis=1)/(2*SIZE**3*omega)
    assert max(squared_vertex(np.zeros(3)))<1e-31
    strength=squared_vertex(BOOST)
    delta=omega+epsilon(BOOST-k)-epsilon(BOOST)
    recoil=epsilon(-k)-epsilon(np.zeros(3))
    gap_final=omega+recoil
    assert np.min(delta-(gamma-2*J*np.sqrt(3))*np.linalg.norm(kh,axis=1))>-1e-12
    index={tuple(v):i for i,v in enumerate(directions)}
    notch=2*np.pi/delta[index[0,1,0]]
    holds=[]
    windings=[(1,0,0),(0,1,0),(0,0,2),(1,1,0),(7,7,0)]
    for t in [.75,2.,notch]:
        prob=strength*(t*np.sinc(delta*t/(2*np.pi)))**2
        holds.append({"time":t,"one_photon_probability_over_q2":sum(prob),
                      "radiated_energy_over_q2":prob@omega,"matter_recoil_over_q2":prob@recoil,
                      "two_boost_net_work_over_q2":prob@gap_final,
                      "selected_single_momentum_probabilities_over_q2":[prob[index[v]] for v in windings]})
    # With J initially off an exact one-photon Wilson-link matrix element is
    # available at finite charge, and the entire finite-time remainder is bounded.
    short=[]
    remainder=(6*J*SHORT_TIME)**2/2
    for p in [np.zeros(3),BOOST]:
        channel=FINITE_CHARGE**2*np.exp(-FINITE_CHARGE**2*variance[0])*squared_vertex(p)
        amplitude=np.sqrt(sum(channel*(SHORT_TIME*np.sinc(omega*SHORT_TIME/(2*np.pi)))**2))
        short.append({"momentum":p, "first_integral_norm":amplitude,
                      "one_photon_probability_interval":[max(0,amplitude-remainder)**2,
                                                          (amplitude+remainder)**2]})
    assert short[0]["one_photon_probability_interval"][1]<short[1]["one_photon_probability_interval"][0]
    return {"N":SIZE,"J":J,"U":ELECTRIC,"gamma":gamma,"momentum_kick":BOOST,"selected_windings":windings,
            "single_link_vacuum_variance":variance,"minimum_moving_sector_gap":float(min(delta)),
            "perturbative_windows":holds,"short_loading":{"charge":FINITE_CHARGE,"duration":SHORT_TIME,
            "state_norm_remainder_bound":remainder,"preparations":short}}


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)):
        return round(float(x),12)+0.
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=clean(calculate())
    path=HERE/"independent_results.json"
    if args.check:
        assert result==json.loads(path.read_text(encoding="utf8"))
        print("3597 independent OK")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
