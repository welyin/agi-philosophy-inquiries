"""Two genuine relative-spin readings on one material with a stored remote spin."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def spin_singlet(n):
    return np.diag((-1.)**np.arange(n))[:,::-1]/math.sqrt(n)


def projectors(n):
    j = (n-1)/2
    m = np.arange(j,-j-1,-1.)
    jp = np.diag(np.sqrt((j-m[1:])*(j+m[1:]+1)),1)
    jz = np.diag(m)
    reflection = (np.eye(2*n)+2*np.block([[jz,jp.T],[jp,-jz]]))/n
    np.testing.assert_allclose(reflection@reflection,np.eye(2*n),atol=1e-14)
    return {s:(np.eye(2*n)+s*reflection)/2 for s in (-1,1)}


def apply_local(state, proj, reader):
    axes = [reader,2,1-reader,3]  # reader, material, other reader, untouched spectator
    ordered = state.transpose(axes)
    out = proj @ ordered.reshape(proj.shape[0],-1)
    return out.reshape(ordered.shape).transpose(np.argsort(axes))


def bits_and_return(n):
    pj = projectors(n)
    pair = spin_singlet(2)
    material_reference = spin_singlet(n)
    psi = np.einsum("ab,ij->abij",pair,material_reference)
    rows, amps = [], []
    corr, joint, total = 0.,0.,0.
    for a in (1,-1):
        for b in (1,-1):
            branch = apply_local(apply_local(psi,pj[a],0),pj[b],1)
            prob = np.vdot(branch,branch).real
            returned = np.einsum("ab,abij->ij",pair,branch)
            amp = (1+(a+b)/n+a*b*(2/n**2-1))/4
            np.testing.assert_allclose(returned,amp*material_reference,atol=2e-15)
            spectator_check = np.einsum("ij,abij->ab",material_reference,branch)
            np.testing.assert_allclose(spectator_check,amp*pair,atol=2e-15)
            rows.append(dict(bits=[a,b],probability=float(prob),signed_return_amplitude=amp,
                             successful_return_joint_probability=amp**2))
            amps.append(amp)
            corr += a*b*prob
            joint += amp**2
            total += prob
    assert abs(total-1)<2e-14 and abs(corr-(2/n**2-1))<2e-14
    corr_mixed = 0.
    for pure in np.eye(4):
        initial = np.einsum("ab,ij->abij",pure.reshape(2,2),material_reference)
        for a in (1,-1):
            for b in (1,-1):
                out = apply_local(apply_local(initial,pj[a],0),pj[b],1)
                corr_mixed += a*b*np.vdot(out,out).real/4
    assert abs(corr_mixed-1/n**2)<2e-14
    return dict(dimension=n,records=rows,mean_bit_product=float(corr),
                mean_bit_product_with_two_independent_hot_readers=float(corr_mixed),
                total_singlet_return_probability=joint,
                discarded_reader_pair_mean_total_spin_squared=2*(1-joint)),np.array(amps)


def run():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    rows,amps=zip(*(bits_and_return(int(n)) for n in cfg["block_dimensions"]))
    # Input is an equal superposition of two matter-spectator singlets.
    x,y=amps
    p0,p1=x@x,y@y
    uses, threshold = 600,16
    def below(n):
        p=1/n**2
        return sum(math.comb(uses,k)*p**k*(1-p)**(uses-k) for k in range(threshold))
    errors=[below(cfg["block_dimensions"][0]),1-below(cfg["block_dimensions"][1])]
    return dict(blocks=rows,classification={"fresh_singlets":uses,"equal_pairs_threshold":threshold,
                                            "error_by_block":errors},successful_unknown_block_test={
        "success":float((p0+p1)/2),"probability_first_block_after_return":float(p0/(p0+p1)),
        "unread_classical_records_balanced_interference_visibility":float(2*(x@y)/(p0+p1)),
        "conditional_first_block_given_plus_plus_and_return":float(x[0]**2/(x[0]**2+y[0]**2))
    })


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-14),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=run()
    target=HERE/"independent_results.json"
    if parser.parse_args().check:
        compare(result,json.loads(target.read_text(encoding="utf-8")))
        print("3539 audit: sequential binary records, heralded material-spectator return and cross-sector interference")
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
