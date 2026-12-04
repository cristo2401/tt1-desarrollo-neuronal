"""Hash the completed delivery without mutating scientific or historical results."""
from datetime import datetime,timezone
from galaxy46.common import ROOT,ART,OUT,put,verify
from galaxy46.learning import verify_models
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.provenance import file_sha256

verify();verify_models()
sessions=load_json(ART/'sessions.json')
assert all(r.get('complete') for r in sessions['rows'])
validation=load_json(OUT/'final_validation.json')
assert validation['numerical_failures']==0 and not validation['historical_changed']
manifest_path=OUT/'delivery_manifest.json';check_path=OUT/'delivery_check.json'
excluded={manifest_path,check_path}
if manifest_path.exists():
    manifest=load_json(manifest_path)
else:
    paths=sorted(p for p in ROOT.rglob('*') if p.is_file() and p not in excluded)
    manifest=put(manifest_path,{'created_utc':datetime.now(timezone.utc).isoformat(),
        'files':{str(p.relative_to(ROOT)):file_sha256(p) for p in paths},
        'bytes':sum(p.stat().st_size for p in paths),
        'excluded_self_and_check':[str(p.relative_to(ROOT)) for p in excluded],
        'scientific_sources_sealed':True,'galaxy5_open':False})
changed=[p for p,h in manifest['files'].items() if file_sha256(ROOT/p)!=h]
unexpected=[str(p.relative_to(ROOT)) for p in ROOT.rglob('*') if p.is_file() and p not in excluded and str(p.relative_to(ROOT)) not in manifest['files']]
if changed or unexpected:raise ValueError({'changed':changed,'unexpected':unexpected})
check=put(check_path,{'files_verified':len(manifest['files']),'bytes_verified':manifest['bytes'],
    'changed':changed,'unexpected':unexpected,'manifest_sha256':file_sha256(manifest_path),
    'sources_verified':len(verify()['files']),'all_experimental_sessions_complete':True})
print(check)
