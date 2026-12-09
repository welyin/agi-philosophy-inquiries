"""Gauge response of the actual filled bipartite cell, with straight Peierls bonds."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
P = json.loads((ROOT/"inputs.json").read_text(encoding="utf8"))
Q = json.loads((ROOT/P["source"]).read_text(encoding="utf8"))
IDENTITY = np.eye(2,dtype=complex)
PAULI = np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]],complex)
STEPS = np.vstack([np.zeros(3),np.eye(3)])


class Material:
    def __init__(self,shear,cells):
        self.f = np.eye(3)
        self.f[0,1] = shear
        ref = STEPS - .25
        self.bonds = ref@self.f.T
        lengths = np.linalg.norm(self.bonds,axis=1)
        initial = np.linalg.norm(ref,axis=1)
        k = Q["kappa_reference"]
        couplings = np.array(Q["bare_reference_t_beta"]) * np.sinh(k*initial)
        ons = np.sum(couplings * (1/np.tanh(k*lengths)-1/np.tanh(k*initial)))
        ratio = Q["contact_amplitude_ratio_A_over_B"]
        self.site = np.array(Q["onsites_reference"])+ons*np.array([ratio,1/ratio])
        angle = np.array(Q["spin_angles_at_reference"])*lengths/initial
        rotations = np.cos(angle)[:,None,None]*IDENTITY
        rotations[1:] += 1j*np.sin(angle[1:])[:,None,None]*PAULI
        self.hops = (couplings/np.sinh(k*lengths))[:,None,None]*rotations
        axis = (np.arange(cells)+.5)*2*np.pi/cells
        kgrid = np.array(np.meshgrid(axis,axis,axis,indexing="ij")).reshape(3,-1).T
        self.terms = np.exp(-1j*kgrid@STEPS.T)[:,:,None,None]*self.hops[None,:,:,:]
        self.zero = np.zeros(3)
        self.e0, self.u0 = self.eigen(self.zero)

    def matrix(self,block,onsite=False):
        h = np.zeros((len(block),4,4),complex)
        h[:,2:,:2] = block
        h[:,:2,2:] = block.conj().swapaxes(-1,-2)
        if onsite:
            h[:,:2,:2] = self.site[0]*IDENTITY
            h[:,2:,2:] = self.site[1]*IDENTITY
        return h

    def combine(self,weights):
        return np.einsum("klab,l->kab",self.terms,weights)

    def eigen(self,shift):
        phase = np.exp(-1j*STEPS@(self.f.T@shift))
        return np.linalg.eigh(self.matrix(self.combine(phase),True))

    def response(self,q):
        eplus,uplus = self.eigen(q/2) if np.any(q) else (self.e0,self.u0)
        eminus,uminus = self.eigen(-q/2) if np.any(q) else (self.e0,self.u0)
        # After averaging k with -k the two interband time orderings have equal real symmetric parts.
        gap = eplus[:,None,2:]-eminus[:,:2,None]
        sinc = np.sinc(self.bonds@q/(2*np.pi))
        vertices = []
        for direction in self.bonds.T:
            j = self.matrix(self.combine(1j*direction*sinc))
            vertices.append(uminus[:,:,:2].conj().swapaxes(-1,-2)@j@uplus[:,:,2:])
        p = self.u0[:,:,:2]@self.u0[:,:,:2].conj().swapaxes(-1,-2)
        static = np.empty((3,3))
        electric = np.empty_like(static)
        for i in range(3):
            for j in range(i+1):
                seagull = self.matrix(self.combine(-self.bonds[:,i]*self.bonds[:,j]*sinc**2))
                contact = np.einsum("nij,nji->n",p,seagull).real.mean()
                zz=(vertices[i].conj()*vertices[j]).real
                static[i,j]=static[j,i]=contact-2*np.mean((zz/gap).sum(axis=(1,2)))
                electric[i,j]=electric[j,i]=2*np.mean((zz/gap**3).sum(axis=(1,2)))
        return static,electric

    def stiffness(self,mag):
        zero,electric=self.response(self.zero)
        axes=np.eye(3)
        # For fixed q direction i, A_j couples to B along e_i cross e_j.
        total=np.zeros((3,3))
        count=np.zeros((3,3))
        rows=[]
        for i in range(3):
            val,_=self.response(axes[i]*mag)
            reduced=(val-zero)/mag**2
            rows.append(reduced.tolist())
            mapping=np.cross(axes[i],axes)
            for j in range(3):
                for h in range(3):
                    if j!=i and h!=i:
                        bj,bh=np.argmax(abs(mapping[j])),np.argmax(abs(mapping[h]))
                        total[bj,bh]+=mapping[j,bj]*mapping[h,bh]*reduced[j,h]
                        count[bj,bh]+=1
        return electric,total/count,abs(zero).max(),rows

    def cone(self):
        def slopes(axis):
            block = np.einsum("l,lab->ab",np.exp(-1j*STEPS@(self.f.T@axis)),self.hops)
            e = np.linalg.eigvalsh(self.matrix(block[None],True))[0]
            return (e[1]-e[0])/2
        dk=1e-4
        axes=np.eye(3)
        diag=np.array([(slopes(dk*x)/dk)**2 for x in axes])
        g=np.diag(diag)
        for i in range(3):
            for j in range(i):
                g[i,j]=g[j,i]=((slopes(dk*(axes[i]+axes[j]))/dk)**2-diag[i]-diag[j])/2
        return g


def modes(electric,magnetic,direction):
    normal=np.asarray(direction,dtype=float)
    normal/=np.linalg.norm(normal)
    cross=np.cross(normal,np.eye(3)).T
    l=np.linalg.cholesky(electric)
    li=np.linalg.inv(l)
    eigen=np.linalg.eigvalsh(li@cross.T@magnetic@cross@li.T)
    return eigen[np.argsort(abs(eigen))[1:]].tolist()


def run(n,shear):
    matter=Material(shear,n)
    q1,q2=P["short_wavenumbers"]
    electric,b1,z0,_=matter.stiffness(q1)
    _,b2,_,_=matter.stiffness(q2)
    b=(q1*q1*b2-q2*q2*b1)/(q1*q1-q2*q2)
    direction=P["independent_ray"]
    direct,_=matter.response(np.array(direction)*q2/np.linalg.norm(direction))
    zero,_=matter.response(matter.zero)
    ray=np.array(direction)/np.linalg.norm(direction)
    cross=np.cross(ray,np.eye(3)).T
    hold=(direct-zero)/q2**2
    cone=matter.cone()
    transform=np.linalg.inv(np.linalg.cholesky(cone))
    ratios=np.linalg.eigvalsh(transform@electric@transform.T)
    err=(ratios[-1]-ratios[0])/(ratios[0]+ratios[-1])
    alpha=2/(ratios[0]+ratios[-1])
    matched=alpha*np.linalg.det(electric)*np.linalg.inv(electric)
    common=modes(electric,matched,direction)
    assert abs(common[0]-common[1]) < 2e-13
    assert abs(common[0]-alpha*ray@electric@ray) < 2e-13
    return {"best_common_light_cone_max_relative_squared_error":float(err),
            "epsilon_to_matter_cone_generalized_roots":ratios.tolist(),
            "best_common_light_speed_squared_along_ray":common[0],
            "matter_speed_squared_along_ray":float(ray@cone@ray),
            "extra_magnetic_stiffness_to_get_best_unirefringent_cone":(matched-b).tolist(),
            "electric":electric.tolist(),"magnetic":b.tolist(),"magnetic_eigenvalues":np.linalg.eigvalsh(b).tolist(),
            "ray_kernel_error":float(np.linalg.norm(hold-cross.T@b@cross)),
            "q_extrapolation":float(np.linalg.norm(b-b2)),"static_uniform_max":float(z0),
            "cone_squared_speeds":matter.cone().tolist(),
            "ray_squared_speeds":modes(electric,b,direction),
            "sheet_gap_mesh":float((matter.e0[:,2]-matter.e0[:,1]).min())}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    else:
        np.testing.assert_allclose(a,b,rtol=3e-7,atol=2e-10)


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    cli.add_argument("--probe",action="store_true")
    args=cli.parse_args()
    if args.probe:
        print(json.dumps(run(14,.16),indent=2))
    else:
        out={str(s):{str(n):run(n,s) for n in P["meshes"]} for s in P["shears"]}
        saved=ROOT/"results.json"
        if args.check:
            compare(out,json.loads(saved.read_text(encoding="utf8")))
            print("3381 gauge response of a filled Kramers cell verified")
        else:
            saved.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")
