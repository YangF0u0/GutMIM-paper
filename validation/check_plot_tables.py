"""Check minimal plotting schemas and directly usable method labels without drawing figures."""
from pathlib import Path
import csv,io,math,sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from common.plot_tables import SCHEMAS,METHOD_NAMES,schema_name,clean_rows

def check():
    palette=list(csv.DictReader((ROOT/'manifests/plot_methods.tsv').open(),delimiter='\t'))
    assert list(palette[0])==['method','color']
    assert len({r['method'] for r in palette})==len(palette)
    count=0
    for path in sorted((ROOT/'figures/source_data').rglob('*.tsv')):
        if 'manuscript' in path.relative_to(ROOT/'figures/source_data').parts:continue
        rows=list(csv.DictReader(path.open(),delimiter='\t'))
        assert rows and list(rows[0])==SCHEMAS[schema_name(path.name)],path
        assert clean_rows(path.name,rows)==rows,path
        for row in rows:
            for column in ('method','method_a','method_b'):
                if column in row:assert row[column] not in METHOD_NAMES,(path,column,row[column])
        if 'fig03' in path.name:
            assert {r['method'] for r in rows}=={r['method'] for r in palette}
        count+=1
    assert count==26
    # Newly generated results drop metadata at the export boundary as well.
    row=dict(method='GutFormer',seed=42,metric='LRAP',value=.5,status='audited',prediction_sha256='private')
    cleaned=clean_rows('multilabel_radar_metrics.tsv',[row])
    assert cleaned==[dict(method='GUT-FORMer',seed=42,metric='LRAP',value=.5)]
    print('plot_tables_checked='+str(count)+'; canonical_method_labels=true; future_export_schema=passed')

if __name__=='__main__': check()
