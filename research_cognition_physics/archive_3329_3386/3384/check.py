"""Optimize the real intra-cell displacement using local inertia and electric readouts."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/"inputs.json").read_text(encoding="utf8"))
spec=importlib.util.spec_from_file_location("filled_exchange", ROOT/CFG["response_code"])
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def gram(sample,frequency):
    weights=np.column_stack((sample.bonds,np.ones(len(sample.bonds))))
    gap=sample.e0[:,None,2:]-sample.e0[:,:2,None]
    vectors=[]
    for row in weights.T:
        j=sample.matrix(sample.combine(1j*row))
        vectors.append(sample.u0[:,:,:2].conj().swapaxes(-1,-2)@j@sample.u0[:,:,2:])
    v=np.array(vectors)
    return np.einsum("ikou,jkou,kou->ij",v.conj(),v,2/(gap*(gap**2+frequency**2))).real/gap.shape[0]


def evaluate(n,shear):
    sample=module.Material(shear,n)
    cone=sample.cone()
    ch=np.linalg.cholesky(cone)
    inverse=np.linalg.inv(ch)
    fixed=np.asarray(CFG["held_displacement_lab"])
    out={}
    for f in CFG["imaginary_frequencies"]:
        block=gram(sample,f)
        electric=block[:3,:3]
        linear=block[:3,3]
        c=block[3,3]
        minimum=electric-np.outer(linear,linear)/c
        d0=-linear/c
        eigen,vectors=np.linalg.eigh(inverse@minimum@inverse.T)
        r1,r2,r3=eigen
        opt=d0+ch@vectors[:,0]*np.sqrt((r2-r1)/c)
        # Fix arbitrary phase of the real minimum vector by a laboratory component.
        if (opt-d0)[0]<0:
            opt=2*d0-opt
        obs=electric+np.outer(linear,fixed)+np.outer(fixed,linear)+c*np.outer(fixed,fixed)
        changed=module.Material(shear,n)
        changed.bonds=changed.bonds+fixed
        assert np.max(abs(obs-gram(changed,f)[:3,:3]))<1e-11
        new=minimum+c*np.outer(opt-d0,opt-d0)
        lifted=np.linalg.eigvalsh(inverse@new@inverse.T)
        assert np.allclose(lifted,[r2,r2,r3])
        ratio=(r3-r2)/(r3+r2)
        direction=np.asarray(CFG["electric_probe_lab"])
        direction=direction/np.linalg.norm(direction)
        dimer=CFG["extra_dimer"]
        pole=2*np.hypot(dimer["hop"],dimer["onsite_half_difference"])
        response=2*dimer["hop"]**2/(pole*(pole*pole+f*f))
        if f==0:
            main_offset=d0+ch@vectors[:,0]*np.sqrt((r3-r1)/c)
            other=ch@vectors[:,1]*np.sqrt((r3-r2)/response)
            target_multiplier=r3
        matched=minimum+c*np.outer(main_offset-d0,main_offset-d0)+response*np.outer(other,other)
        spectrum=np.linalg.eigvalsh(inverse@matched@inverse.T)
        if f==0:
            assert np.allclose(matched,target_multiplier*cone,atol=2e-13)
        # A free intra-cell electrostatic potential cancels the new cross block.
        new_linear=linear+c*fixed
        assert np.max(abs(obs-np.outer(new_linear,new_linear)/c-minimum)) < 1e-11
        out[str(f)]={"gram":block.tolist(),
                     "free_internal_voltage_worst_error":float((r3-r1)/(r3+r1)),
                     "extra_dimer_gap":float(pole),"canonical_main_shift_for_two_roles":main_offset.tolist(),
                     "extra_dimer_vector_lab":other.tolist(),"two_role_generalized_roots":spectrum.tolist(),
                     "two_role_absolute_directional_readout":float(direction@matched@direction),"optimal_center":d0.tolist(),
                     "whitened_min_eigenvalues":eigen.tolist(),"one_optimal_position":opt.tolist(),
                     "minimum_worst_squared_speed_error":float(ratio),
                     "directional_electric_original":float(direction@electric@direction),
                     "directional_electric_held_position":float(direction@obs@direction),
                     "normalized_det_min":float(np.linalg.det(minimum)/np.linalg.det(cone))}
    return out


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=2e-7,atol=2e-10)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    result={str(n):evaluate(n,CFG["shear"]) for n in CFG["meshes"]}
    f=ROOT/"results.json"
    if args.check:
        compare(result,json.loads(f.read_text()))
        print("3384 Schur complement, global embedding bound and held-out probe verified")
    else:
        f.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
