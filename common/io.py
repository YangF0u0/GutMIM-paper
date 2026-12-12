import csv,hashlib,json,os,sys
from contextlib import contextmanager
from pathlib import Path
PAPER_ROOT=Path(__file__).resolve().parents[1]
def source_root():
    root=Path(os.environ.get("GUTMIM_RESEARCH_ROOT",PAPER_ROOT.parent)).resolve()
    if not (root/"model/task_adaptation.py").is_file():raise FileNotFoundError("set GUTMIM_RESEARCH_ROOT to the authoritative research source")
    return root
def task_root(name):return PAPER_ROOT/"tasks"/name
def config(name):return json.loads((task_root(name)/"config.json").read_text())
def sha256_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def read_tsv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream,delimiter='\t'))
@contextmanager
def arguments(values):
    old=sys.argv[:];sys.argv=[old[0],*map(str,values)]
    try:yield
    finally:sys.argv=old
def invoke(function,values=()):
    with arguments(values):return function()
