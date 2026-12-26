import csv,hashlib,json,os,sys
from contextlib import contextmanager
from pathlib import Path
PAPER_ROOT=Path(__file__).resolve().parents[1]
def source_root():
    return Path(os.environ.get('GUTMIM_DATA_ROOT', Path.cwd())).expanduser().resolve()
def model_directory():
    value = os.environ.get('GUTMIM_MODEL_DIR')
    root = Path(value).expanduser() if value else PAPER_ROOT.parent/'GutMIM/pretrained/gutmim'
    if not (root/'manifest.json').is_file():
        raise FileNotFoundError('provide --model with the complete pretrained/gutmim bundle')
    return root.resolve()
def output_root(name):
    return Path(os.environ.get('GUTMIM_OUTPUT_DIR',PAPER_ROOT/'outputs')).expanduser().resolve()/name
def task_root(name):return PAPER_ROOT/"tasks"/name
def config(name, args=None):
    from common.options import resolve_options
    return resolve_options(name, args)

def input_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else source_root() / path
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
