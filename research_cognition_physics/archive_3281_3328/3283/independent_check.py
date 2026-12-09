"""Operational characteristic function of a closed random walk on the charged ring."""
import argparse
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

HERE=Path(__file__).resolve().parent


def weights(angles, size, beta):
    # Principal representatives cover precisely one copy of every discrete momentum.
    j=np.arange(-size//2,size//2)
    phase=(angles[:,None]+2*np.pi*j)/size
    return np.exp(-2*beta*size**2*np.sin(phase/2)**2).sum(axis=1)


def closed_walk(size,beta,cut):
    # Uniformization on a much larger periodic line; its Fourier transform is the
    # probability distribution of the displacement of Poisson forward/backward jumps.
    side=2**int(np.ceil(np.log2(4*size*(cut+1))))
    angles=2*np.pi*np.fft.fftfreq(side)
    probabilities=np.fft.ifft(np.exp(-2*beta*size**2*np.sin(angles/2)**2)).real
    return_probability=sum(probabilities[::size]) if side%size==0 else weights(np.array([0.]),size,beta)[0]/size
    n=np.arange(-cut,cut+1)
    distribution=probabilities[(n*size)%side]/return_probability
    x=beta*size**2
    def displacement_bound(k):
        z=k/x
        return 2*np.exp(-k*np.arcsinh(z)+x*z*z/(np.sqrt(1+z*z)+1))
    # Bound periodic alias by the probability of leaving the unreduced interval.
    tail=min(1.,displacement_bound(size*(cut+1))/return_probability)
    alias=min(1.,displacement_bound(side-size*cut)/return_probability)
    assert alias<1e-12
    assert abs(distribution.sum()-1)<tail+1e-12
    return n,distribution,tail,alias,return_probability


def calculate():
    conf=json.loads((HERE/"independent_inputs.json").read_bytes())
    beta,cut=conf["beta"],conf["winding_cutoff"]
    x,w=leggauss(160)
    angles=np.pi*x
    output={}
    for size in conf["ring_sizes"]:
        z0=weights(np.array([0.]),size,beta)[0]
        values=weights(angles,size,beta)/z0
        n,p,tail,alias,ret=closed_walk(size,beta,cut)
        series=np.cos(np.outer(angles,n))@p
        np.testing.assert_allclose(series,values,atol=tail+2e-12)
        # Haar-distributed initial face angles, with a final coherent ancilla reset.
        success=(w/2)@(values**2)
        np.testing.assert_allclose(success,p@p,atol=tail+2e-12)
        harmonics={}
        for h in conf["probed_flux_charges"]:
            eigen=(w@(values*np.cos(h*angles)))/(w@values)
            np.testing.assert_allclose(eigen,p[cut+h]/p[cut],rtol=4e-12)
            harmonics[str(h)]={"temporal_transfer":eigen,
                               "planar_loop_log":conf["planar_loop_area"]*np.log(eigen),
                               "Villain_planar_loop_log":-conf["planar_loop_area"]*h*h/(2*beta)}
        output[str(size)]={"postselected_single_face_probability_Haar":success,
                           "all_six_independent_faces":success**6,
                           "mean_absolute_winding":np.sum(abs(n)*p),
                           "phase_pi_log10_reset_probability":2*np.log10(weights(np.array([np.pi]),size,beta)[0]/z0),
                           "walk_return_probability":ret,"conditional_tail_upper":tail,
                           "harmonics":harmonics}
    return output


def compare(a,b):
    for k,v in a.items():
        if isinstance(v,dict):
            compare(v,b[k])
        else:
            np.testing.assert_allclose(v,b[k],rtol=1e-9,atol=5e-13)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    out=HERE/"independent_results.json"
    values=calculate()
    if cli.parse_args().check:
        compare(values,json.loads(out.read_bytes()))
        print("3283 independent ring windings, real reset cost and compact planar loops checked")
    else:
        out.write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
