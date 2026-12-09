"""One local receiver after a controlled charge pulse at a distinct site."""
import argparse
import importlib.util
import itertools
import json
import math
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def load_curl():
    spec = importlib.util.spec_from_file_location("real3757", HERE / "../3757/independent_check.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.curl, m.difference


def realspace(dev, inp):
    n = dev["cells_per_axis"]
    curl, diff = load_curl()
    def stiffness(current):
        b = curl(current)
        for i in range(3):
            b[i] += dev["lambda"]*diff(diff(b[i],i),i,adjoint=True)
        return curl(b,adjoint=True)
    source = np.zeros((3,n,n,n))
    source[0,0,0,0] = 1.
    offsets = inp["offsets_yz"]
    s = 2*np.pi*dev["f0_Hz"]*1e-12
    # Coefficients of the retarded voltage in (t/50 ps)^2.
    coeff = []
    term = source
    for m in range(inp["realspace_terms"]):
        coeff.append([term[0,0,y,z] for y,z in offsets])
        term = -stiffness(term)*(s*50)**2/((2*m+1)*(2*m+2))
    nodes, weights = np.polynomial.legendre.leggauss(20)
    wa, wb = inp["receiver_ps"]
    w = inp["full_edge_width_ps"]
    a,b,c = np.meshgrid(nodes,nodes,nodes,indexing="ij")
    prob = weights[:,None,None]*weights[None,:,None]*weights[None,None,:]/8
    # B active for the nominal central box convolved with the edge pulse.
    clock = (wa+wb)/2 + a*(wb-wa)/2 + (b-c)*w/2
    ans = []
    for i in range(len(offsets)):
        row = np.array(coeff)[:,i]
        sampled = sum(sign*np.polynomial.polynomial.polyval(((clock-t0)/50)**2,row)
                      for t0,sign in zip(inp["source_ps"],[1,-1]))
        ans.append(s*inp["z"]*(wb-wa)*float(np.sum(prob*sampled)))
    return ans, np.array(coeff)


def spectral(dev, inp):
    n = dev["cells_per_axis"]
    source, receiver = inp["source_ps"],inp["receiver_ps"]
    w = inp["full_edge_width_ps"]
    phase_by_offset = np.zeros(len(inp["offsets_yz"]))
    absorption = np.zeros(len(dev["temperatures_K"]))
    for k in itertools.product(range(n),repeat=3):
        if not any(k):
            continue
        wave = 2*np.pi*np.array(k)/n
        d = 2*np.sin(wave/2)
        curl = np.cross(d,np.eye(3)).T
        eigen, modes = np.linalg.eigh(curl.T@np.diag(1+dev["lambda"]*d*d)@curl)
        for i in (1,2):
            nu = math.sqrt(eigen[i])
            f = dev["f0_Hz"]*nu
            u = inp["z"]*modes[0,i]**2/(2*n**3*nu)
            osc = 2*np.pi*f*1e-12
            filt = np.sinc(f*w*1e-12)
            def amp(times):
                return filt*(np.exp(1j*osc*times[0])-np.exp(1j*osc*times[1]))
            aa,bb = amp(source),amp(receiver)
            for j,(y,z) in enumerate(inp["offsets_yz"]):
                phase_by_offset[j] -= 2*u*np.cos(wave[1]*y+wave[2]*z)*(bb*aa.conjugate()).imag
            for j,T in enumerate(dev["temperatures_K"]):
                absorption[j] += .5*u*abs(bb)**2/math.tanh(dev["Planck_Js"]*f/(2*dev["Boltzmann_J_per_K"]*T))
    return phase_by_offset,np.exp(-absorption)


def calc(inp):
    dev=read(HERE/inp["network"])
    actual_z = read(HERE/inp["pinned"])["rows"][0]["z"]
    assert inp["z"]==actual_z
    phase, visibility=spectral(dev,inp)
    real, coeff=realspace(dev,inp)
    assert max(abs(phase-real))<2e-12
    assert not np.any(coeff[0])  # no source kick overlaps a receiver edge
    out=[]
    for i,p in enumerate(phase):
        obs=[]
        for T,Q in zip(dev["temperatures_K"],visibility):
            bias=Q*abs(math.sin(p))
            costs=math.ceil(-2*math.log(inp["error_target"])/bias**2)
            obs.append({"T_K":T,"no_source_fringe_modulus":float(Q),"binary_probability_gap":float(bias),
                        "ideal_Hoeffding_repetitions_per_symbol":costs})
        nz=np.flatnonzero(np.abs(coeff[:,i])>1e-14)
        out.append({"receiver_offset_yz":inp["offsets_yz"][i],"phase_earlier_A_rad":float(p),
                    "phase_earlier_A_from_realspace_rad":real[i],"phase_later_A_on_B_rad":0.,
                    "first_nonzero_cosine_series_order_in_time":int(2*nz[0]),"readout":obs})
    return {"rows":out}


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: check(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): check(x,y)
    else:
        np.testing.assert_allclose(a,b,rtol=3e-9,atol=1e-12)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    o=calc(read(HERE/"independent_inputs.json"))
    if p.parse_args().check:
        check(o,read(HERE/"independent_results.json"))
        print("3761 PASS: retarded real-space and chronological Weyl receiver, thermal/count costs")
    else:
        (HERE/"independent_results.json").write_text(json.dumps(o,indent=2)+"\n",encoding="utf-8")