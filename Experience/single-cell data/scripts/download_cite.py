"""Download the official CITE artifact and verify its published SHA-256."""
import hashlib
import json
from pathlib import Path
import requests
ROOT = Path(__file__).resolve().parents[1]
files = json.loads((ROOT / 'manifests/mendeley_files.json').read_text())
f = next(x for x in files if x['filename'] == 'op_cite_inputs_0.h5ad')
dest = ROOT / 'data' / f['filename']
part = dest.with_suffix('.partial')
if not dest.exists():
    with requests.get(f['content_details']['download_url'], stream=True, timeout=(30,120)) as r:
        r.raise_for_status()
        with part.open('wb') as out:
            for chunk in r.iter_content(8*1024*1024):
                out.write(chunk)
                print(out.tell(), '/', f['size'], flush=True)
    assert part.stat().st_size == f['size'], 'Incorrect file size'
    assert hashlib.file_digest(part.open('rb'), 'sha256').hexdigest() == f['content_details']['sha256_hash'], 'Checksum mismatch'
    part.rename(dest)
with dest.open('rb') as inp:
    actual = hashlib.file_digest(inp, 'sha256').hexdigest()
assert actual == f['content_details']['sha256_hash']
(ROOT/'manifests/download_verified.json').write_text(json.dumps({'file':dest.name,'sha256':actual,'bytes':dest.stat().st_size,'source':'https://data.mendeley.com/datasets/hhny5ff7yj/1','license':'CC BY 4.0'},indent=2))
print('Verified:',dest,flush=True)
