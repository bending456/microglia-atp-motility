"""Transcribe Table S3 of Cserép et al. (2022) from its versioned PDF.
Output rows are published summary statistics, not independent processes.
"""
from pathlib import Path
import csv, requests, hashlib, re
import pymupdf
src='https://pmc-oa-opendata.s3.amazonaws.com/PMC9513806.1/mmc1.pdf'
r=requests.get(src,timeout=60)
r.raise_for_status()
assert hashlib.sha256(r.content).hexdigest()=='12fca748f53ab03d502735ab23c018bf9c11691085debcb969462beaf40b229a'
with pymupdf.open(stream=r.content,filetype='pdf') as d:
    table=d[6].get_text().split('Supplemental Table 3.')[-1]
groups=re.findall(r'(?:(E15|P1|P8|P15|P90)\s+)?([1-4])(?:st|nd|rd|th)\s+(\d+)%\s+(\d+)%\s+(\d+)%',table)
assert len(groups)==20
with Path(__file__).with_name('cserep_table_s3.csv').open('w',encoding='utf-8',newline='') as out:
    w=csv.writer(out,lineterminator='\n')
    w.writerow(['age','quarter_from_neuron','median_percent','first_quartile','third_quartile','doi'])
    for a,q,mid,lo,hi in groups:
        if a: age=a
        if q=='1':assert a
        w.writerow([age,q,mid,lo,hi,'10.1016/j.celrep.2022.111369'])
        if q in ('1','4'): print(age,q,mid)

