"""Compare the frozen round 2079 table to this runtime, including signed zeros."""
import hashlib
import json
import math
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent


def compare(saved, fresh, path, zero_sign_differences):
    if type(saved) is not type(fresh):
        raise ValueError(f'different types at {path}')
    if isinstance(saved, dict):
        if saved.keys() != fresh.keys():
            raise ValueError(f'different keys at {path}')
        for key in sorted(saved):
            compare(saved[key], fresh[key], f'{path}/{key}', zero_sign_differences)
    elif isinstance(saved, list):
        if len(saved) != len(fresh):
            raise ValueError(f'different lengths at {path}')
        for i, (a, b) in enumerate(zip(saved, fresh)):
            compare(a, b, f'{path}/{i}', zero_sign_differences)
    elif saved != fresh:
        raise ValueError(f'changed value at {path}: {saved!r}, {fresh!r}')
    elif isinstance(saved, float) and saved == 0 and math.copysign(1,saved) != math.copysign(1,fresh):
        zero_sign_differences.append(path)


def canonical(value):
    if isinstance(value, dict):
        return {k:canonical(v) for k,v in value.items()}
    if isinstance(value, list):
        return [canonical(x) for x in value]
    if isinstance(value,float) and value==0:
        return 0.0
    return value


if __name__ == '__main__':
    item = json.loads((HERE/'acceptance.json').read_bytes())
    for name in ['check.py','results.json']:
        expected, = [sha for path,sha in item['sha256'].items()
                     if path.endswith('/2079/'+name)]
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest() != expected:
            raise ValueError('frozen file changed: '+name)
    fresh = runpy.run_path(str(HERE/'check.py'))['compute']()
    saved = json.loads((HERE/'results.json').read_bytes())
    differences = []
    compare(saved, fresh, '', differences)
    digest = hashlib.sha256(json.dumps(canonical(fresh),sort_keys=True,
                                      allow_nan=False).encode()).hexdigest()[:12]
    print(json.dumps(dict(canonical_signature=digest, signed_zero_paths=differences)))
