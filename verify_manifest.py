from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
fail=[];count=0
for line in (root/'MANIFEST.sha256').read_text().splitlines():
    digest,name=line.split('  ',1);p=root/name;count+=1
    if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:fail.append(name)
if fail:raise SystemExit('Missing or changed files:\n'+'\n'.join(fail))
print(f'All {count} delivery hashes match.')
