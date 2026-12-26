from __future__ import annotations
from common.io import output_root
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable
import numpy as np
from common.io import source_root, task_root
ROOT = source_root()
TASK = task_root('disease_classification')
TABLES = output_root('disease_classification') / 'tables'
PREDICTIONS = output_root('disease_classification') / 'results'
VALIDATION = output_root('disease_classification') / 'results/validation'
EVAL_DATA = ROOT / 'data/eval_data'
SINGLE_RUNS = output_root('disease_classification') / 'models/single_label'
SELECTION_SEED = 42
VALIDATION_FRACTION = 0.2
FOLDS = 5
DISEASE_ORDER = ['Migraine', 'Autism spectrum disorder (ASD)', 'Attention deficit/hyperactivity disorder (ADHD)', 'Seasonal allergies', 'Diabetes', 'Small intestinal bacterial overgrowth (SIBO)', 'Irritable bowel syndrome (IBS)', 'Inflammatory bowel disease (IBD)', 'Clostridioides difficile infection (CDI)', 'Acid reflux']
DISEASE_CATEGORIES = {'Migraine': 'Neurologic & Psychiatric', 'Autism spectrum disorder (ASD)': 'Neurologic & Psychiatric', 'Attention deficit/hyperactivity disorder (ADHD)': 'Neurologic & Psychiatric', 'Seasonal allergies': 'Immune & Allergic', 'Diabetes': 'Cardiometabolic & Renal', 'Small intestinal bacterial overgrowth (SIBO)': 'GI & Hepatobiliary', 'Irritable bowel syndrome (IBS)': 'GI & Hepatobiliary', 'Inflammatory bowel disease (IBD)': 'GI & Hepatobiliary', 'Clostridioides difficile infection (CDI)': 'GI & Hepatobiliary', 'Acid reflux': 'GI & Hepatobiliary'}
DISEASE_ALIASES = {'Acid reflux': ['acid reflux', 'gerd', 'gastroesophageal reflux', 'gastro-oesophageal reflux'], 'Attention deficit/hyperactivity disorder (ADHD)': ['adhd', 'attention deficit hyperactivity disorder'], 'Autism spectrum disorder (ASD)': ['asd', 'autism spectrum disorder', 'autism'], 'Clostridioides difficile infection (CDI)': ['cdi', 'clostridioides difficile', 'clostridium difficile', 'c difficile'], 'Diabetes': ['diabetes', 'diabetes mellitus'], 'Inflammatory bowel disease (IBD)': ['ibd', 'inflammatory bowel disease', 'crohn disease', "crohn's disease", 'ulcerative colitis'], 'Irritable bowel syndrome (IBS)': ['ibs', 'irritable bowel syndrome'], 'Migraine': ['migraine', 'migraines'], 'Seasonal allergies': ['seasonal allergies', 'hay fever', 'allergic rhinitis'], 'Small intestinal bacterial overgrowth (SIBO)': ['sibo', 'small intestinal bacterial overgrowth']}

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda : handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), default=json_default)

def fingerprint(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode('utf-8')).hexdigest()

def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.ndarray,)):
        return value.tolist()
    if isinstance(value, (Path,)):
        return str(value)
    raise TypeError(f'value is not JSON serializable: {type(value).__name__}')

def normalize_text(value: Any) -> str:
    if value is None:
        return ''
    try:
        if np.isnan(value):
            return ''
    except (TypeError, ValueError):
        pass
    text = str(value).replace('\ufeff', '').strip().casefold()
    text = re.sub('[\\s_./-]+', ' ', text)
    return re.sub('[^a-z0-9+ ]+', '', text).strip()

def parse_binary(value: Any) -> int | None:
    text = normalize_text(value)
    if text in {'true', '1', 'yes', 'y', 'positive', 'pos', 'present', 'case'}:
        return 1
    if text in {'false', '0', 'no', 'n', 'negative', 'neg', 'absent', 'not present'}:
        return 0
    if text in {'', 'na', 'n a', 'nan', 'none', 'null', 'unknown', 'unk', 'not known', 'not reported', 'missing', 'not available', 'unspecified'}:
        return None
    return None

def is_explicit_healthy(value: Any) -> bool:
    text = normalize_text(value)
    accepted = {'healthy', 'healthy control', 'healthy controls', 'healthy volunteer', 'healthy volunteers', 'healthy subject', 'healthy subjects', 'healthy participant', 'healthy participants', 'healthy individual', 'healthy individuals', 'normal healthy', 'normal healthy control', 'normal healthy controls', 'healthy donor', 'healthy donors'}
    return text in accepted

def disease_mentions(value: Any, labels: Iterable[str]) -> list[str]:
    text = normalize_text(value)
    if not text:
        return []
    hits = []
    for label in labels:
        aliases = DISEASE_ALIASES.get(label, [label])
        for alias in aliases:
            normalized = normalize_text(alias)
            if normalized and re.search('(?:^| )' + re.escape(normalized) + '(?:$| )', text):
                hits.append(label)
                break
    return hits

def stable_unit_id(row: dict[str, Any], sample_id: str) -> tuple[str, str]:
    project = str(row.get('BioProject', '') or '').strip()
    participant = str(row.get('Participant_Id', '') or '').strip()
    biosample = str(row.get('BioSample', '') or '').strip()
    run = str(row.get('Run', '') or '').strip()
    if participant and project:
        return (f'project:{project}|participant:{participant}', 'project_participant')
    if biosample:
        return (f'biosample:{biosample}', 'biosample_only')
    if run:
        return (f'run:{run}', 'run_only')
    return (f'sample:{sample_id}', 'sample_only')

def stable_slug(value: str) -> str:
    value = normalize_text(value).replace(' ', '_')
    value = re.sub('[^a-z0-9_]+', '', value)
    return value or 'unnamed'

def write_tsv(path: Path, rows: list[dict[str, Any]], columns: list[str] | None=None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if columns is None:
        columns = list(rows[0]) if rows else []
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter='\t', lineterminator='\n', extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({key: tsv_cell(row.get(key)) for key in columns})

def tsv_cell(value: Any) -> Any:
    if value is None:
        return 'NA'
    if isinstance(value, (dict, list, tuple, set)):
        return canonical_json(list(value) if isinstance(value, set) else value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return 'NA' if not np.isfinite(value) else float(value)
    if isinstance(value, float) and (not math.isfinite(value)):
        return 'NA'
    return value

def read_tsv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle, delimiter='\t'))

def read_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def write_json(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, default=json_default) + '\n', encoding='utf-8')

def config() -> dict[str, Any]:
    from common.io import config as defaults
    return defaults('disease_classification')
