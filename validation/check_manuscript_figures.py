"""Check published manuscript figures and direct plotting tables without redrawing."""
import csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def check():
    with (ROOT/'manifests/manuscript_figures.tsv').open() as stream:
        index=list(csv.DictReader(stream,delimiter='\t'))
    assert list(index[0])==['figure_id','panel_id','figure_file','data_file']
    assert len({r['figure_id'] for r in index})==14
    figures={r['figure_file'] for r in index};tables={r['data_file'] for r in index}
    assert len(figures)==14
    assert tables=={str(p.relative_to(ROOT)) for p in (ROOT/'figures/source_data/manuscript').iterdir() if p.is_file()}
    for name in figures:
        path=ROOT/name
        assert path.resolve().is_relative_to(ROOT.resolve())
        with path.open('rb') as stream:assert stream.read(5)==b'%PDF-'
    for name in tables:
        path=ROOT/name
        with path.open(newline='') as stream:
            reader=csv.reader(stream,delimiter='\t' if path.suffix=='.tsv' else ',')
            header=next(reader)
            assert all(header) and len(header)==len(set(header)),name
            assert not any(c in header for c in ['status','status_detail','prediction_sha256','reference_file','metadata_file','classifier_checkpoint','frozen_feature_cache']),name
            count=0
            for row in reader:
                assert len(row)==len(header),name
                assert not any('/data/home/' in value or 'C:\\Users\\' in value for value in row),name
                for field in ('method','method_a','method_b'):
                    if field in header:assert row[header.index(field)] not in {'GutFormer','Gut-Former','PhyloSpec','Taxa-PA-LR','Uncorrected','MGMAdapter','gEPICS-AllowedLeakage'},name
                count+=1
            assert count,name
    print('manuscript_figures='+str(len(figures))+'; direct_plot_tables='+str(len(tables)))
if __name__=='__main__':check()
