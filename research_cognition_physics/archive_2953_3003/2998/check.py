"""Finite history excitation, coherent endpoint selector, loaded read and reciprocal write."""
import argparse
import itertools
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
OLD = json.loads((HERE/CFG["previous"]).read_text(encoding="utf-8"))
I2 = np.eye(2)
I3 = np.eye(3)


def pair(z):
    return [float(z.real),float(z.imag)]


def registered_switch():
    # One physical pair of sites, restricted to one down spin.
    had = np.array([[1,1],[1,-1]],complex)/np.sqrt(2)
    p = np.array([[1,-1],[-1,1]],complex)/2
    phase = np.diag([1,1j])
    native = np.exp(-1j*np.pi/4)*phase @ (I2+(1j-1)*p) @ phase
    np.testing.assert_allclose(native,had,atol=1e-15)
    decode = np.kron(native,native)
    basis = np.array([[1,1,1,1],[1,1,-1,-1],[1,-1,1,-1],[1,-1,-1,1]]).T/2
    b = decode @ basis
    expected = [1,-1j,1,1j]  # vac-complement symmetric state, h1,h2,h3
    for r in (0,1):
        diag = np.ones(4,complex)
        for raw_site,delta in [(2,-np.pi/2),(3,np.pi/2)]:
            alpha = (-delta/2) % np.pi
            for site in range(4):
                n = int(site==raw_site)
                echo = np.exp(1j*alpha*(r+n-2*r*n))
                diag[site] *= echo*np.exp(-1j*alpha*(r+n))
        np.testing.assert_allclose(b.conj().T @ np.diag(diag) @ b,np.diag(np.array(expected)**r),atol=1e-14)


def one_body(r):
    a = np.diag(np.exp(1j*np.pi*np.array(OLD["loop_eigenphases_in_pi"])))
    b = np.diag([(-1j)**r,1,(1j)**r]) @ a
    h = np.zeros((15,15),complex)
    seam = np.zeros_like(h)
    for (x,y),w in zip(OLD["bonds"],[I3,I3,a,I3,I3,b]):
        i,j = slice(3*x,3*x+3),slice(3*y,3*y+3)
        h[j,i] = -OLD["single_hopping"]*w
        h[i,j] = h[j,i].conj().T
        if (x,y)==(4,0):
            seam[j,i],seam[i,j] = h[j,i],h[i,j]
    return h,seam


def triple_operator(op, cost):
    # Both selector endpoints are diagonal in precisely the same color basis.
    # Color-major Fock ordering with one color of each kind gives three distinguishable positions.
    xyz = list(itertools.product(range(5),repeat=3))
    dims = [np.eye(5)]*3
    out = np.diag([cost*sum(x!=y for x,y in itertools.combinations(row,2)) for row in xyz]).astype(complex)
    for color in range(3):
        factors = dims.copy()
        factors[color] = op[color::3,color::3]
        out += np.kron(np.kron(*factors[:2]),factors[2])
    return out


def solve(case, cost):
    triple = case=="triple"
    time = CFG["triple_time"] if triple else CFG["single_time"]
    wave, readout, bounds = [],[],[]
    for r in range(2):
        h,seam = one_body(r)
        if triple:
            h,seam = triple_operator(h,cost),triple_operator(seam,0)
            psi = np.eye(1,len(h)).T
        else:
            # Left partner stores the three orthogonal reference colors.
            psi = np.eye(len(h),3,dtype=complex)/np.sqrt(3)
        en,v = np.linalg.eigh(h)
        final = v @ (np.exp(-1j*en*time)[:,None]*(v.conj().T @ psi))
        wave.append(final)
        amplitude = np.vdot(psi,final)
        readout.append(float(abs(amplitude)**2 if triple else amplitude.real))
        rest = h-seam
        comm = rest @ seam - seam @ rest
        ncoeff = (np.linalg.norm(rest @ comm-comm @ rest,2)+2*np.linalg.norm(seam @ comm-comm @ seam,2))/24
        bounds.append(ncoeff)
    overlap = np.vdot(wave[0],wave[1])
    assert abs(overlap) <= 1+1e-12
    result = {}
    for fraction in CFG["write_angles_in_pi"]:
        angle = fraction*np.pi
        c,s = np.cos(angle),np.sin(angle)
        p = s**2
        source = []
        for phase_fraction in CFG["readback_phases_in_pi"]:
            z = np.exp(1j*np.pi*phase_fraction)
            # Source-amplitude component after native inverse exchange and R phase.
            ret = c*c*wave[0]+s*s*z*wave[1]
            other = 1j*c*s*(wave[0]-z*wave[1])
            ps = float(np.vdot(ret,ret).real)
            assert abs(ps + np.vdot(other,other).real-1) < 1e-12
            assert abs(ps-(1-p)**2-p**2-2*p*(1-p)*(z*overlap).real) < 1e-12
            source.append(ps)
        result[str(round(p,2))] = {
            "source_returns_at_0_pi2_pi": source, "dephased_source_return": (1-p)**2+p**2,
            "ordinary_readout": (1-p)*readout[0]+p*readout[1],
            "ledger_joint_coherence_magnitude": float(c*s*abs(overlap))}
    eps = CFG["error"]
    norm = 3*cost+12 if triple else 4
    total = (2*eps["each_write_or_reverse_angle_error"]+eps["clock_halfwidth"]*norm
             +time*eps["controlled_loaded_hamiltonian_operator_norm"]+eps["preparation_and_detector_half_trace_error"]
             +eps["optional_splitting_unitary_error"]+eps["additional_whole_word_hardware_error"])
    return {"branch_readouts":readout,"joint_probe_overlap":pair(overlap),"writes":result,
            "max_systematic_probability_error":total,
            "sufficient_strang_slices":math.ceil(np.sqrt(time**3*max(bounds)/eps["optional_splitting_unitary_error"]))}


def evaluate():
    registered_switch()
    e = CFG["error"]
    return {"one":solve("single",0.),"three":{str(int(u)):solve("triple",u) for u in CFG["holdout_pair_costs"]},
            "write_times":[float(np.pi*f/CFG["g"]) for f in CFG["write_angles_in_pi"]],
            "independent_shots_per_binary_setting": math.ceil(math.log(2*e["settings_bound"]/e["joint_failure"])/(2*e["shot_probability_radius"]**2))}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=2e-10,atol=1e-10)


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    flag=arg.add_mutually_exclusive_group(required=True)
    flag.add_argument("--write",action="store_true")
    flag.add_argument("--check",action="store_true")
    args=arg.parse_args()
    result=evaluate()
    target=HERE/"results.json"
    if args.write:
        with target.open("x",encoding="utf-8") as out:
            json.dump(result,out,allow_nan=False,indent=2)
            out.write("\n")
    else:
        compare(result,json.loads(target.read_text(encoding="utf-8")))
        print("2998: local conditional switch, written history, one/three-carrier phase readback passed")
