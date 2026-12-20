"""Export the multipanel preprint figure package, editable source and parameter tables."""
import hashlib, zipfile
from io import BytesIO
from pathlib import Path
from sections import labels,texts,BASE,equations
import verify
captions=[s.replace('**','') for s in texts if s.startswith('**Figure ')]
assert len(captions)==len(labels)
names=['README.md','SOURCE_DATA.md','paper.md','appendix.md','supplement.md','requirements.txt',
       'figures.py','sections.py','equations.py','build_pdf.py','build_docx.py','verify.py','package_figures.py','probability_check.py','check_controls.py']
names+=['REPRODUCE.md','PARAMETER_ORIGINS.md','compare_outputs.py',
        'extract_review_observers.py','extract_review_checks.py']
names+=sorted(p.name for p in BASE.glob('plot_*.py'))
names+=[p.relative_to(BASE).as_posix() for p in verify.parameter_files+verify.source_files]
names+=[f'equations/eq_{i:02d}.{ext}' for i in range(1,equations+1) for ext in ['pdf','png']]
names+=[f'figures/figure_{k}.{ext}' for k in labels for ext in ['pdf','png']]
assert len(set(names))==len(names)
contents={p:(BASE/p).read_bytes() for p in names}
contents["Figure_legends.txt"]=('\n\n'.join(captions)+'\n').encode('utf8')
checks={key:hashlib.sha256(v).hexdigest() for key,v in contents.items()}
contents['SHA256SUMS.txt']=''.join(h+'  '+key+'\n' for key,h in checks.items()).encode()
dest=BASE/'Microglia_figures_parameters_and_equations.zip'
buf=BytesIO()
with zipfile.ZipFile(buf,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p,data in contents.items(): z.writestr(p,data)
dest.write_bytes(buf.getvalue())
with zipfile.ZipFile(dest) as z:
    assert z.testzip() is None and len(z.namelist())==len(contents)
    assert all(hashlib.sha256(z.read(p)).hexdigest()==h for p,h in checks.items())
    print('Verified',len(z.namelist()),'entries in',dest.name)
