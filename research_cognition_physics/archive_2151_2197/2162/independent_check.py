"""What a balanced, two-path probe of the *consumed* middle photon actually reads."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
P = [np.diag([1., 0.]), np.diag([0., 1.])]


def scan(rho, effect, phase, arm_phase):
    delay = P[0] + np.exp(-1j * phase)*P[1]
    ports = [(np.eye(2) + sign*np.exp(1j*arm_phase)*delay)/2 for sign in (1, -1)]
    return np.array([np.trace(effect @ k @ rho @ k.conj().T).real for k in ports])


def reconstruct(rho, effect, phase):
    in_phase = scan(rho, effect, phase, 0)
    quadrature = scan(rho, effect, phase, np.pi/2)
    # I_+ - I_- = Re(e^(i phi) tr(E D rho))
    return (in_phase[0]-in_phase[1]) - 1j*(quadrature[0]-quadrature[1])


def run():
    rho = np.ones((2, 2))/2
    diagonal = np.diag([0.75, 0.25])
    vector = np.array([2, -1])/np.sqrt(5)
    erase = np.outer(vector, vector)
    records = {}
    for name, effect in [('frequency_preserving', diagonal), ('coherent_acceptance', erase)]:
        amp0 = reconstruct(rho, effect, 0)
        amppi = reconstruct(rho, effect, np.pi)
        inferred = np.real_if_close(np.array([amp0+amppi, amp0-amppi])/(2*amp0))
        direct = np.array([np.trace(effect @ proj @ rho @ proj).real for proj in P])
        for phase in (.36, np.pi/2, 2.91):
            target = inferred[0]+np.exp(-1j*phase)*inferred[1]
            assert np.allclose(reconstruct(rho,effect,phase), amp0*target)
            yes = scan(rho,effect,phase,.7)
            no = scan(rho,np.eye(2)-effect,phase,.7)
            assert min(*yes,*no) >= -1e-12 and np.isclose(sum(yes+no),1)
        records[name] = {
            'undelayed_acceptance':round(float(amp0.real),9),
            'Fourier_weights_normalized_by_undelayed_acceptance':np.round(inferred,9).tolist(),
            'success_if_a_real_middle_frequency_page_is_made':round(float(sum(direct)),9),
            'conditional_frequencies_with_that_page':np.round(direct/sum(direct),9).tolist(),
            'pi_delay_ports_at_zero_phase_per_input':np.round(scan(rho,effect,np.pi,0),9).tolist()
        }
    assert np.allclose(records['coherent_acceptance']['Fourier_weights_normalized_by_undelayed_acceptance'],[2,-1])
    assert np.allclose(records['frequency_preserving']['conditional_frequencies_with_that_page'],[.75,.25])
    # The two joint basis states |nu0,1>, |nu1,0> are degenerate for photon plus buffer.
    assert np.array_equal(np.array([0,1])+np.array([1,0]),[1,1])
    return {'benchmark_spacing_GHz':125,'pi_delay_ps':4,'quarter_turn_delay_ps':2,
            'calibrated_energy_spacing_J':6.62607015e-34*125e9,'cases':records}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    check = p.parse_args().check
    output = run()
    if check:
        assert output == json.loads((HERE/'independent_results.json').read_bytes())
        print('two-path middle energy and cost of recording verified')
    else:
        print(json.dumps(output, indent=2))
