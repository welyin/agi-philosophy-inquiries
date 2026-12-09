"""Physical Gauss-sector matrices with quantum links and a separately phased Wilson loop."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def compute():
    p=json.loads((HERE/'independent_inputs.json').read_text(encoding='utf8'))
    source=json.loads((HERE/p['settings']).read_text(encoding='utf8'))
    length=source['sites']
    out={}
    for key in ('neutral_baseline_sites','compensated_baseline_sites'):
        background=np.array([int(i+1 in source[key]) for i in range(length)])
        fields=[]
        states=[]
        for E in itertools.product(p['flux_bits'], repeat=length):
            field=np.array(E)
            density=background+np.roll(field,1)-field
            if np.all((density==0)|(density==1)):
                fields.append(E)
                states.append(density)
        where={e:k for k,e in enumerate(fields)}
        size=len(states)
        W=np.zeros((size,size),complex)
        W[where[(1,)*length],where[(0,)*length]]=np.exp(1j*p['externally_referenced_W_phase_rad'])
        W=W+W.conj().T
        phases=np.array(source['common_link_phases_rad'])
        labels=(-1.)**np.array([E[-1] for E in fields])
        sign=(-1)**(len(source[key])-1)
        spectra=[]
        fixed_W_spectra=[]
        therm=[]
        for boundary in [1,sign]:
            H=np.zeros_like(W)
            for i,(e,n) in enumerate(zip(fields,states)):
                H[i,i]=sum((j+1)*(p['diagonal_matter_increment']*n[j]+
                                      p['diagonal_link_increment']*e[j]) for j in range(length))
                for j in range(length):
                    if not (e[j]==0 and n[j]==1 and n[(j+1)%length]==0):continue
                    after=list(e)
                    after[j]=1
                    k=where[tuple(after)]
                    value=-p['hopping_in_energy_units']*np.exp(1j*phases[j])
                    if j==length-1:value*=boundary
                    H[k,i]=value
                    H[i,k]=value.conjugate()
            if not spectra:
                original=H.copy()
            transformed=labels[:,None]*original*labels if boundary==-1 else original
            assert np.max(abs(H-transformed)) < 1e-12
            energies,U=np.linalg.eigh(H)
            spectra.append(energies)
            beta=p['inverse_temperature_in_units_of_inverse_energy']
            probs=np.exp(-beta*(energies-energies.min()))
            therm.append(float(np.sum(probs*energies)/probs.sum()))
            fixed_W_spectra.append(np.linalg.eigvalsh(H+p['W_coefficient']*W))
        assert np.max(abs(W+labels[:,None]*W*labels)) < 1e-12
        out[key]={'gauss_sector_size':size,'fixed_particle_number':len(source[key]),
                  'same_source_all_level_difference':float(max(abs(spectra[0]-spectra[1]))),
                  'two_mean_thermal_energies':therm,
                  'largest_spectral_difference_with_fixed_independent_W':float(max(abs(fixed_W_spectra[0]-fixed_W_spectra[1]))),
                  'ground_energy_difference_with_fixed_independent_W':float(fixed_W_spectra[1][0]-fixed_W_spectra[0][0])}
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    p=HERE/'independent_results.json'
    result=compute()
    if parser.parse_args().check:
        frozen=json.loads(p.read_text(encoding='utf8'))
        assert result.keys()==frozen.keys()
        for key,values in result.items():
            assert values.keys()==frozen[key].keys()
            for item,value in values.items():
                np.testing.assert_allclose(value,frozen[key][item],rtol=1e-9,atol=1e-11)
        print('3865 independent: two Gauss sectors, conjugacy, thermodynamics and Wilson control verified')
    else:
        p.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
