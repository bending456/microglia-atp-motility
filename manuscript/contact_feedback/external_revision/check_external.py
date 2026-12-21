"""Recompute Table 7 and the metric sensitivity from archived analysis tables."""
from pathlib import Path
import argparse,csv
HERE=Path(__file__).resolve().parent
D=HERE.parent/'independent_evidence'
def rows(name):
    with (D/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def select(row,**test):
    return all(str(row[key])==str(value) for key,value in test.items())
def sign_probe(source,toward,rear,metric,case):
    signs={}
    for row in source:
        name=row['soma']
        mode=row['mode'] if 'mode' in row else row['tracking']
        pair=signs.setdefault((name,mode),{})
        if 'sector' in row:
            pair[row['sector']]=float(row[metric])
        else:
            pair['toward']=float(row[toward])
            pair['away']=float(row[rear])
    ids={x[0] for x in signs}
    modes={x[1] for x in signs}
    assert len(modes)==2 and 'fixed' in modes
    modes=['fixed',next(iter(modes-{'fixed'}))]
    active=[{name for name in ids if signs[name,m]['away']<0<signs[name,m]['toward']} for m in modes]
    shared=active[0]&active[1]
    return [case,metric,len(ids),len(active[0]),len(active[1]),len(shared),' + '.join(sorted(shared))]
def main():
    p=[r for r in rows('movie_sector_changes') if select(r,inner_um=10,outer_um=24,half_angle=45,baseline_start=-6,window_start=16)]
    s=[r for r in rows('sun_sensitivity') if select(r,inner=15,outer=32,sector_width=90,minute=20)]
    w=[r for r in rows('wagner_changes') if select(r,inner_um=10,outer_um=24,half_angle=45,baseline=0,minute=20)]
    test=[]
    for group,series in [('Pietramale 2025',p),('Sun 2019',s),('Wagner 2026',w)]:
        if series is s:
            for threshold in ['mean','30','60','90']:
                test.append(sign_probe([r for r in s if r['threshold']==threshold],'front_change','back_change',threshold,group))
        else:
            for metric in ['mean_pct','above96_point_change','mean_over_soma_pct']:
                test.append(sign_probe(series,None,None,metric,group))
    assert [r[5] for r in test]==[2,2,2,1,1,1,1,3,2,1],test
    for row in [test[0],test[3],test[7]]:
        assert [row[3],row[4],row[5]]==dict(zip(('Pietramale 2025','Sun 2019','Wagner 2026'),([2,3,2],[3,1,1],[3,4,3])))[row[0]]
    assert [int(r['both_centres_exceed_lateral']) for r in rows('same_locations')]==[2,1,2]
    assert len([r for r in rows('lesion_summary') if int(r['relative_min']) in (20,45) and int(r['lesions_above_baseline'])==7])==2
    assert [round(float(r['ratio_to_5min']),2) for r in rows('zhao_fig4e') if int(r['min_after_ADP_removal'])==30]==[1.78,1.97]
    assert [r['median_percent'] for r in rows('cserep_table_s3') if r['age']=='P90' and r['quarter_from_neuron'] in ('1','4')]==['46','1']
    assert [int(r['events']) for r in rows('workbook_summary') if r['panel']=='4c'][:2]==[20,2]
    assert round(max(float(r['shift_um']) for r in rows('wagner_timeseries')),1)==13.3
    print('External film counts, Table 7 and selected assay results verified.')
    return [['study','measure','locations','fixed','updated','overlap','overlap_ids']]+test
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--write',action='store_true')
    args=ap.parse_args()
    dst=HERE/'sensitivity.csv'
    records=main()
    if args.write:
        with dst.open('w',encoding='utf-8',newline='') as out:
            csv.writer(out,lineterminator='\n').writerows(records)
    with dst.open('r',encoding='utf-8',newline='') as inp:
        assert list(csv.reader(inp))==[list(map(str,r)) for r in records]

