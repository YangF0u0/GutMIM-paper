"""Check the single published PNG set and its direct plotting tables."""
from pathlib import Path
from collections import defaultdict
import csv,hashlib,math,statistics,struct,sys

ROOT=Path(__file__).resolve().parents[1]
def read(path):
    with path.open() as f:return list(csv.DictReader(f,delimiter='\t' if path.suffix=='.tsv' else ','))

def check():
    index=read(ROOT/'manifests/figures.tsv')
    assert list(index[0])==['figure_id','panel_id','figure_file','data_file']
    figures={r['figure_file'] for r in index}
    tables={r['data_file'] for r in index if r['data_file']}
    assert len(figures)==14 and len({r['figure_id'] for r in index})==14
    assert figures=={str(p.relative_to(ROOT)) for p in (ROOT/'figures').glob('*.png')}
    assert tables=={str(p.relative_to(ROOT)) for p in (ROOT/'figures/source_data').iterdir() if p.is_file()}
    assert not any(p.is_dir() for p in (ROOT/'figures/source_data').iterdir())
    assert not list((ROOT/'figures').rglob('*.pdf')) and not list((ROOT/'figures').rglob('*.svg'))
    for name in figures:
        path=ROOT/name
        with path.open('rb') as f:header=f.read(24)
        assert header[:8]==b'\x89PNG\r\n\x1a\n'
        assert all(v>0 for v in struct.unpack('>II',header[16:24]))
    seen={}
    aliases={'GutFormer','Gut-Former','PhyloSpec','Taxa-PA-LR','Uncorrected','MGMAdapter','gEPICS-AllowedLeakage'}
    for name in sorted(tables):
        path=ROOT/name;digest=hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest not in seen,('duplicate table',name,seen.get(digest))
        seen[digest]=name
        with path.open() as f:
            reader=csv.reader(f,delimiter='\t' if path.suffix=='.tsv' else ',');columns=next(reader)
            assert all(columns) and len(columns)==len(set(columns))
            assert not set(columns)&{'status','status_detail','prediction_sha256','reference_file','metadata_file','classifier_checkpoint','frozen_feature_cache'}
            count=0
            for row in reader:
                assert len(row)==len(columns),name
                assert not any('/data/home/' in v or 'C:\\Users\\' in v for v in row)
                for field in ['method','method_a','method_b']:
                    if field in columns:assert row[columns.index(field)] not in aliases,name
                count+=1
            assert count,name
    folder=ROOT/'figures/source_data'
    samples=read(folder/'fig03c_burden_sample_metrics.tsv')
    methods={r['method'] for r in read(ROOT/'manifests/plot_methods.tsv')}
    assert len(samples)==4017 and {r['method'] for r in samples}==methods
    assert len({(r['method'],r['seed'],r['sample_id']) for r in samples})==len(samples)
    grouped=defaultdict(list)
    for r in samples:grouped[r['method'],r['sample_id'],r['K']].append(float(r['set_f1']))
    strata=defaultdict(list)
    for (m,s,k),values in grouped.items():
        assert len(values)==3
        strata[m,k].append(statistics.mean(values))
    summary=read(folder/'fig03c_burden_summary.tsv');assert len(summary)==78
    for r in summary:
        values=strata[r['method'],r['K']];mean=statistics.mean(values)
        half=1.96*statistics.stdev(values)/math.sqrt(len(values))
        expected={'mean_f1':mean,'ci_low':max(0,mean-half),'ci_high':min(1,mean+half),'n_samples':len(values)}
        for key,value in expected.items():assert math.isclose(float(r[key]),value,abs_tol=1e-12)
    sys.path.insert(0,str(ROOT))
    from common.plot_tables import clean_rows
    assert clean_rows('multilabel_radar_metrics.tsv',[dict(method='GutFormer',seed=42,metric='LRAP',value=.5,status='unused')])==[dict(method='GUT-FORMer',seed=42,metric='LRAP',value=.5)]
    print('figures=14 PNG; unique plotting tables='+str(len(tables))+'; canonical method names and burden summaries passed')

if __name__=='__main__':check()
