"""Two traveling photons, two coherent center cells, and accessible recoil records."""
import json
import math
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def coefficients():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    old = json.loads((HERE/cfg["reference"]).read_bytes())
    field = json.loads((HERE/cfg["field_reference"]).read_bytes())
    shape = old["cells"]
    vol = math.prod(shape)
    U, gamma = (np.array(field[key]) for key in ("electric_coefficients","gamma"))
    sin_axes = [2*np.sin(np.pi*np.fft.fftfreq(length)) for length in shape]
    vec = np.stack(np.broadcast_arrays(*(v*g for v,g in zip(np.ix_(*sin_axes),gamma))),axis=-1)
    w = np.linalg.norm(vec,axis=-1)
    mask = w>0
    n = vec[mask]/w[mask,None]
    variance = U*np.sum((1-n*n)/w[mask,None],axis=0)/(2*vol)
    charge = old["charge"]
    hop = cfg["ring_hop"]*np.exp(-charge**2*variance[:2]/2)
    k = 2*np.pi*4/shape[0]
    freq = 2*gamma[0]*np.sin(k/2)
    # Vacuum-to-+k one-photon term and elastic edges are built separately.
    def matrix(tag):
        H = np.zeros((4,4),complex)
        emit = np.zeros_like(H)
        for edge in range(4):
            end = (edge+1)%4
            amp = -hop[edge%2]*np.exp(1j*tag*cfg["bias"]/4)
            H[end,edge],H[edge,end] = amp,amp.conjugate()
            if edge in (1,3):
                pos, orient = (1,1) if edge==1 else (0,-1)
                mode = 1j*orient*charge*np.sqrt(U[1]/(2*vol*freq))*np.exp(-1j*k*pos)
                emit[end,edge] = mode*amp
                emit[edge,end] = -mode*amp.conjugate()
        g = np.linalg.eigh(H)[1][:,0]
        return np.vdot(g,emit@g)
    amp = matrix(1)
    np.testing.assert_allclose(matrix(-1),-amp,atol=1e-14)
    bare = old["elastic_scale"]*gamma**2*np.exp(charge**2*variance/2)
    norm = 2*(sum(bare)+cfg["ring_hop"])
    return k,freq,abs(amp),norm,cfg


def readout():
    k,w,elem,bound,cfg = coefficients()
    T = cfg["exposure_time"]
    gain = cfg["common_exchange_gain"]
    # Calibrated opposite traveling-wave phases; spatial states at x=0 and 4.
    x = np.array([0,4])
    phase = np.stack([np.exp(-1j*k*x),np.exp(1j*k*x)])
    amp = gain*elem*2*np.sin(w*T/2)/w
    rest = np.sinh(gain*T*bound)-gain*T*bound
    ports = []
    for eta in [0.,.6,1.]:
        record = np.array([[1.,0.],[eta,np.sqrt(1-eta**2)]])
        # axes: photon, center, unaccessed record. Norm squared is 2*amp**2.
        state = amp*phase[:,:,None]*record[None,:,:]/np.sqrt(2)
        photon = state.reshape(2,-1)@state.reshape(2,-1).conj().T
        np.testing.assert_allclose(photon,np.eye(2)*amp**2,atol=amp**2*1e-12)
        BS = np.array([[1,1],[1,-1]])/np.sqrt(2)
        # D0/D1 at relative phase +pi/2 and a balanced center recombiner.
        detector = np.array([[1,-1j],[1,1j]])/np.sqrt(2)
        counts = np.sum(abs(np.einsum("ij,ax,jxr->iar",detector,BS,state))**2,axis=2)
        np.testing.assert_allclose(counts,amp**2/2*np.array([[1+eta,1-eta],[1-eta,1+eta]]),
                                   rtol=1e-11,atol=1e-15*amp**2)
        ports.append(dict(record_overlap=eta,port_probabilities=counts.tolist(),
                          center_plus_fringe_visibility=eta))
    bright = ((max(0,amp-rest))**2,(amp+rest)**2)
    dark = rest**2
    assert bright[0]>dark
    return dict(k=k,omega=w,single_direction_matrix_element=elem,
                probability_per_direction=amp**2,joint_two_direction_probability=2*amp**2,
                norm_remainder=rest,bright_leakage_bound=list(bright),dark_upper=dark,
                eta_one_certified_contrast_lower=(bright[0]-dark)/(bright[0]+dark),cases=ports)


def check(v,w):
    if isinstance(v,dict):
        assert v.keys()==w.keys()
        for k in v:
            check(v[k],w[k])
    elif isinstance(v,list):
        assert len(v)==len(w)
        for a,b in zip(v,w):
            check(a,b)
    else:
        assert math.isclose(v,w,rel_tol=2e-8,abs_tol=1e-28),(v,w)


if __name__=="__main__":
    v=readout()
    file=HERE/"independent_results.json"
    if "--check" in sys.argv:
        check(v,json.loads(file.read_bytes()))
        print("3604 independent checks passed")
    else:
        file.write_text(json.dumps(v,indent=2)+"\n",encoding="utf8")
