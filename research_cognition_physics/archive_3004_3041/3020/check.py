"""Two mobile charges and an open finite plaquette strip with a common calibrated field."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


class PairStrip:
    def __init__(self,L,cap,e,b,t):
        self.L,self.e,self.b,self.t=L,e,b,t
        self.loops=list(itertools.product(range(-cap,cap+1),repeat=L))
        self.nloop=len(self.loops)
        labels=[(n,p,m) for n in self.loops for p in range(L+1) for m in range(L+1)]
        ident={item:i for i,item in enumerate(labels)}
        ns=np.array([v[0] for v in labels])
        positions=np.array([(v[1],v[2]) for v in labels])
        plus,minus=positions.T
        self.dipole=plus-minus
        edges=np.arange(L)
        string=(edges>=plus[:,None]).astype(int)-(edges>=minus[:,None]).astype(int)
        self.top=ns+string
        self.bottom=-ns
        self.vertical=np.diff(np.pad(ns,((0,0),(1,1))),axis=1)
        # Boundary convention: vertical flux points upwards; the upper divergence
        # is the top outgoing minus incoming, less the upwards vertical input.
        source=(np.arange(L+1)==plus[:,None]).astype(int)-(np.arange(L+1)==minus[:,None]).astype(int)
        np.testing.assert_array_equal(np.diff(np.pad(self.top,((0,0),(1,1))),axis=1)-self.vertical,source)
        np.testing.assert_array_equal(np.diff(np.pad(self.bottom,((0,0),(1,1))),axis=1)+self.vertical,0)
        self.el0=e/4*(np.sum(self.top**2+self.bottom**2,axis=1)+np.sum(self.vertical**2,axis=1))
        self.labels=labels
        self.ident=ident
        self.contact=np.asarray(plus==minus,dtype=float)
        # CP commutes with the biased Hamiltonian. The neutral ground state and
        # D-written spectrum lie in its positive block, including both C parities.
        orbit=np.full(len(labels),-1,dtype=int)
        sizes=[]
        for j,(n,p,m) in enumerate(labels):
            if orbit[j]>=0:
                continue
            other=ident[n[::-1],L-m,L-p]
            orbit[[j,other]]=len(sizes)
            sizes.append(1 if j==other else 2)
        self.orbit=orbit
        self.weights=1/np.sqrt(np.array(sizes)[orbit])
        self.nblock=len(sizes)
        self.representatives=np.array([np.flatnonzero(orbit==i)[0] for i in range(self.nblock)])
        self.D=self.dipole[self.representatives]
        self.paircontact=self.contact[self.representatives]
        bare=self.el0[self.representatives]+L*b+4*t
        self.matrix=np.diag(bare)
        self.gauge_off=np.zeros((self.nloop,self.nloop))
        gauge_index={n:i for i,n in enumerate(self.loops)}
        for j,(n,p,m) in enumerate(labels):
            neighbors=[]
            if p<L:
                neighbors.append((ident[n,p+1,m],-t))
            if m<L:
                neighbors.append((ident[n,p,m+1],-t))
            for f in range(L):
                if n[f]<cap:
                    updated=n[:f]+(n[f]+1,)+n[f+1:]
                    neighbors.append((ident[updated,p,m],-b/2))
                    if p==m==0:
                        aa,bb=gauge_index[n],gauge_index[updated]
                        self.gauge_off[aa,bb]=self.gauge_off[bb,aa]=-b/2
            for k,coupling in neighbors:
                v=coupling*self.weights[j]*self.weights[k]
                r,s=orbit[j],orbit[k]
                self.matrix[r,s]+=v
                self.matrix[s,r]+=v

    def static_line(self):
        vals=[]
        for separation in range(self.L+1):
            ix=[self.ident[n,0,separation] for n in self.loops]
            h=np.diag(self.el0[ix]+self.L*self.b)+self.gauge_off
            vals.append(float(np.linalg.eigvalsh(h)[0]))
        return [v-vals[0] for v in vals]

    def separated_subspace(self):
        far=abs(self.D)>=self.L-1
        field=np.linalg.eigvalsh(self.matrix[np.ix_(far,far)])[0]-np.linalg.eigvalsh(self.matrix)[0]
        one=2*self.t*np.eye(self.L+1)-self.t*(np.eye(self.L+1,k=1)+np.eye(self.L+1,k=-1))
        free=np.kron(one,np.eye(self.L+1))+np.kron(np.eye(self.L+1),one)
        distances=np.abs(np.arange(self.L+1)[:,None]-np.arange(self.L+1)).ravel()
        mask=distances>=self.L-1
        kinetic=np.linalg.eigvalsh(free[np.ix_(mask,mask)])[0]-np.linalg.eigvalsh(free)[0]
        return {"minimum_separation":self.L-1,"energy_above_ground_for_far_only":float(field),
                "same_hard_walls_free_kinetic_only":float(kinetic)}

    def h(self,F,extra):
        offset=2*F/self.e
        explicit=self.e/4*(np.sum((self.top+offset)**2+(self.bottom+offset)**2,axis=1)
                           +np.sum(self.vertical**2,axis=1))
        source_baseline=self.e*self.L*offset**2/2
        np.testing.assert_allclose(explicit-self.el0-source_baseline,-F*self.dipole,atol=2e-14)
        return self.matrix+np.diag(-F*self.D+extra*self.paircontact)

    def summary(self,fields,extra):
        h0=self.h(0,extra)
        E,V=np.linalg.eigh(h0)
        vx=V.T@(self.D*V[:,0])
        excited=next(i for i in range(1,len(E)) if abs(vx[i])**2>1e-8)
        peaks=np.sum(vx**2)
        selected=(0,excited)
        pol=[]
        radii=[]
        singles=[]
        for i in selected:
            vector=V[:,i]
            trans=V.T@(self.D*vector)
            others=np.arange(len(E))!=i
            assert np.min(abs(E[others]-E[i]))>1e-8
            pol.append(float(2*np.sum(trans[others]**2/(E[others]-E[i]))))
            radii.append(float(vector**2@abs(self.D)))
            singles.append(float(vector**2@self.paircontact))
        configs={}
        for F in fields:
            new,W=np.linalg.eigh(self.h(F,extra))
            indices=list(selected)  # ordered lines in this symmetry sector; brightness can exchange
            dipoles=[float(W[:,j]**2@self.D) for j in indices]
            energies=[float(new[j]-E[i]) for i,j in zip(selected,indices)]
            strengths=abs(W.T@(self.D*W[:,0]))**2
            configs[str(F)]={"level_shifts_relative_empty_field":energies,
                             "new_gap":float(new[indices[1]]-new[indices[0]]),
                             "gap_shift":energies[1]-energies[0],"induced_dipoles":dipoles,
                             "first_four_positive_lines_and_absolute_dipole_weights":[
                                 [float(new[j]-new[0]),float(strengths[j])] for j in range(1,5)],
                             "overlap_with_unbiased":[float(abs(W[:,j]@V[:,i])**2)
                                                      for i,j in zip(selected,indices)]}
        return {"positive_CP_dimension":self.nblock,"ground_energy":float(E[0]),
                "selected_odd_line_index_in_CP_positive":excited,"odd_gap":float(E[excited]-E[0]),
                "total_dipole_weight":float(peaks),"fraction_in_selected_line":float(vx[excited]**2/peaks),
                "polarizabilities":[float(x) for x in pol],"mean_absolute_separation":radii,
                "coincidence_probabilities":singles,"by_calibrated_applied_force":configs,
                "first_four_unbiased_gaps_and_dipole_weights":[[float(E[i]-E[0]),float(vx[i]**2)]
                                                              for i in range(1,5)]}


def compute(cfg):
    old=json.loads((HERE/cfg["neutral_strip"]).read_bytes())
    e,b,t=cfg["electric"],cfg["magnetic"],cfg["each_matter_hop"]
    assert (e,b,cfg["loop_cap"])==(old["electric"],old["magnetic"],old["plaquette_flux_limit"])
    data={}
    for L in cfg["plaquettes"]:
        strip=PairStrip(L,cfg["loop_cap"],e,b,t)
        data[str(L)]={"pinned_end_separation_energies_above_screened_vacuum":strip.static_line(),
                      "separated_state_certificate":strip.separated_subspace(),
                      "main":strip.summary(cfg["applied_forces"],cfg["baseline_contact"])}
        read=data[str(L)]["main"]["by_calibrated_applied_force"][str(cfg["applied_forces"][-1])]
        read["actuator_force_excited_minus_ground"]=(
            e/2*cfg["field_offset_gradient_per_actuator_length"]
            *(read["induced_dipoles"][1]-read["induced_dipoles"][0]))
        budget=cfg["prospective_accuracy"]
        data[str(L)]["two_window_gap_shift_error_bound"]=2*(
            2*budget["other_loaded_H_norm"]+2*L*budget["F_calibration"]+budget["one_gap_readout"])
        if L==max(cfg["plaquettes"]):
            data[str(L)]["same_pure_gauge_single_charge_and_long_string_contact_competitor"]=strip.summary(
                [cfg["applied_forces"][-1]],cfg["independent_contact_competitor"])
    return data


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    else:
        np.testing.assert_allclose(a,b,atol=6e-10,rtol=5e-10)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args=cli.parse_args()
    values=compute(json.loads((HERE/"inputs.json").read_bytes()))
    path=HERE/"results.json"
    if args.write:
        with path.open("w",encoding="utf-8") as f:
            json.dump(values,f,indent=2,allow_nan=False)
            f.write("\n")
    else:
        compare(values,json.loads(path.read_bytes()))
        print("3020: joint Gauss sectors, static and mobile pair spectra, dipole response and source force verified")
