"""Two-observer transfer invariants for a physically non-forward elastic collision."""

import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def energy(mass, p, b):
    return math.sqrt(mass**2 + b * sum(v*v for v in p))


def boost(transfer, velocity, b):
    e, (x, y, z) = transfer
    gamma = 1 / math.sqrt(1 - velocity**2 / b)
    return gamma * (e - velocity*x), (gamma*(x - velocity*e/b), y, z)


def scalar_inference(q, k, w, eq, ek, ew, lab_energy_error):
    low_den = (k-ek)**2 - (q+eq)**2
    high_den = (k+ek)**2 - (q-eq)**2
    assert w > ew and k > ek and q > eq and low_den > 0
    return [((w-ew)**2-lab_energy_error**2)/high_den, (w+ew)**2/low_den]


def endpoint_pair(mass, b, q, e):
    ratio = e/q
    midpoint_energy = math.sqrt((mass**2 + (b*q*q-e*e)/4)/(1-ratio**2/b))
    midpoint_p = ratio*midpoint_energy/b
    lo, hi = midpoint_p - q/2, midpoint_p + q/2
    assert abs(energy(mass, [hi], b)-energy(mass, [lo], b)-e) < 1e-12
    return [lo, hi]


def close(x, y):
    return math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-12)


def lab_vs_moving(masses, bs, p, speed):
    rows = []
    for index, (m, b) in enumerate(zip(masses, bs)):
        sign = 1 if index == 0 else -1
        old_p, new_p = -sign*p, sign*p
        old_e = energy(m, [old_p], b)
        new_e = energy(m, [new_p], b)
        e = new_e-old_e
        q = new_p-old_p
        w, (k, _, _) = boost((e, [q,0,0]), speed, b)
        moved_in = boost((old_e,[old_p,0,0]), speed, b)
        moved_out = boost((new_e,[new_p,0,0]), speed, b)
        assert close(moved_out[0]-moved_in[0], w)
        assert close(moved_out[1][0]-moved_in[1][0], k)
        assert close(-w/k, speed)
        assert close((w*w-e*e)/(k*k-q*q), b)
        rows.append({'rest_energy':m, 'lab_in_out_p':[old_p,new_p], 'lab_change':[e,q],
                     'new_change':[w,k], 'individually_inferred_velocity':-w/k,
                     'b_from_transfer':(w*w-e*e)/(k*k-q*q),
                     'b_outer':scalar_inference(abs(q),abs(k),abs(w),.01,.02,.02,.003)})
    return rows


def compact(data):
    if isinstance(data, dict):
        return {k:compact(v) for k,v in data.items()}
    if isinstance(data, (list, tuple)):
        return [compact(item) for item in data]
    if isinstance(data, float):
        return 0 if abs(data) < 1e-11 else float(f'{data:.11g}')
    return data


def run():
    old = json.loads((HERE.parent/'../archive_1855_1892/1892'/'inputs.json').read_bytes())
    old_result = json.loads((HERE.parent/'../archive_1855_1892/1892'/'results.json').read_bytes())
    masses = [old['complete_carrier_low_rest_energy_benchmark_in_KG'],old['reaction_body_rest_energy']]
    p = old['laboratory_momenta_in_KG_over_c'][-1]
    speed = .6
    universal = lab_vs_moving(masses,[1.,1.],p,speed)
    split = lab_vs_moving(masses,[1.,1.44],p,speed)
    residual = [sum(row['new_change'][i] for row in split) for i in [0,1]]
    assert abs(residual[0]) > .04 and abs(residual[1]) > .04
    assert split[0]['b_outer'][1] < split[1]['b_outer'][0]
    # When the only physical exchange is transverse, both mixed-material books close.
    transverse_a = boost((0.,[0.,2*p,0.]),speed,1.)
    transverse_b = boost((0.,[0.,-2*p,0.]),speed,1.44)
    assert close(transverse_a[0]+transverse_b[0],0)
    assert all(close(x+y,0) for x,y in zip(transverse_a[1],transverse_b[1]))
    # If the effective observer connections can vary, nonzero e and q may both be blind.
    q, e = 4.,1.
    r = e/q
    blind=[]
    for i,(m,b) in enumerate(zip(masses,[1.,1.44])):
        v = 2*r/(1+r*r/b)
        endpoints = endpoint_pair(m,b,q,e)
        sign = 1 if i == 0 else -1
        if i:
            endpoints.reverse()
        transformed = boost((sign*e,[sign*q,0.,0.]),v,b)
        assert close(transformed[0],-sign*e) and close(transformed[1][0],sign*q)
        blind.append({'b':b,'velocity':v,'momentum_endpoints':endpoints,
                      'lab_change':[sign*e,sign*q],'new_change':[transformed[0],transformed[1][0]]})
    # Independently varying multiplicative calibrations in the moving detector.
    hidden_scale = split[0]['new_change'][1]/abs(split[1]['new_change'][1])
    assert all(close(split[0]['new_change'][i]+hidden_scale*split[1]['new_change'][i],0)
               for i in (0,1))
    ga = 1/math.sqrt(1-speed**2)
    gb = 1/math.sqrt(1-speed**2/1.44)
    expected = -(ga-gb)**2/(ga*gb)
    determinant = (ga-gb)**2 - speed**2*(ga-gb)*(ga-gb/1.44)
    assert close(expected,determinant)
    return compact({'units':'E_KG and E_KG/c_lab; speeds in c_lab',
                    'eligibility_of_original_thermal_carrier':old_result['eligibility_per_ready_trial'],
                    'errors_q_k_w_and_lab_transfer_energy':[.01,.02,.02,.003],
                    'common_velocity':speed,'common_b':universal,'distinct_b':split,
                    'distinct_b_moving_residual_energy_momentum':residual,
                    'same_velocity_boost_difference_determinant':determinant,
                    'unregistered_B_detector_gain_that_hides_b_split':hidden_scale,
                    'transverse_undetectable_changes':[transverse_a,transverse_b],
                    'nonzero_energy_blind':blind})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    check = parser.parse_args().check
    result = run()
    body = json.dumps(result,indent=2)+'\n'
    dest = HERE/'independent_results.json'
    if check:
        assert json.loads(dest.read_bytes()) == result
    else:
        dest.write_text(body,encoding='utf-8')
    print('1893 independent',hashlib.sha256(body.encode()).hexdigest()[:12])
