from dataclasses import dataclass
import math
import re
GENUS_KEY_RE = re.compile('^genus:(\\d+)$')
PLACEHOLDER_RE = re.compile('(?:^|[^a-z0-9])(?:uncultured|unclassified|unknown|unidentified|unassigned|unresolved|uncharacterized|unnamed|bacterium|bacteria)(?:$|[^a-z0-9])', re.IGNORECASE)
NUMBERED_PLACEHOLDER_RE = re.compile('(?:^|[^A-Z0-9])(?:UCG|UCA|UBA|GCA|GCF|CAG|RUG|GUT|OTU|ASV)[-_ ]*\\d+[A-Z]?(?:$|[^A-Z0-9])', re.IGNORECASE)
GROUP_PLACEHOLDER_RE = re.compile('(?:^|[\\s_-])group(?:$|[\\s_-])', re.IGNORECASE)
EXPLICIT_GENUS_EXCEPTIONS = {'genus:3316': {'raw_name': 'Prevotellaceae_UCG-003', 'display_name': 'Prevotellaceae_UCG003', 'reason': 'documented_genus_level_placeholder:user_recognized_t2d_cohort', 'literature_name': 'Prevotellaceae_UCG003', 'literature_match_type': '用户认可的文献分类群'}, 'genus:6103': {'raw_name': 'Escherichia-Shigella', 'display_name': 'Escherichia-Shigella', 'reason': 'user_specified_composite_genus', 'literature_name': 'Escherichia', 'literature_match_type': '用户指定的文献对应'}}

@dataclass(frozen=True)
class GenusNameDecision:
    qualified: bool
    display_name: str
    reason: str
    taxonomy_evidence: str

def _as_positive_int(value: object) -> int | None:
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number <= 0 or (not number.is_integer()):
        return None
    return int(number)

def qualify_genus_name(genus_key: object, genus_taxon_id: object, raw_name: object) -> GenusNameDecision:
    key = str(genus_key).strip()
    key_match = GENUS_KEY_RE.fullmatch(key)
    taxon_id = _as_positive_int(genus_taxon_id)
    name = '' if raw_name is None else str(raw_name).strip()
    if not key:
        return GenusNameDecision(False, '', 'missing_genus_key', '')
    if key_match is None:
        return GenusNameDecision(False, name, 'key_not_in_genus_namespace', '')
    if taxon_id is None:
        return GenusNameDecision(False, name, 'missing_or_invalid_genus_taxon_id', '')
    key_id = int(key_match.group(1))
    if key_id != taxon_id:
        return GenusNameDecision(False, name, 'genus_key_taxon_id_mismatch', '')
    taxonomy_evidence = 'genus-level vocabulary slot (MODEL_RANKS index 5) and matching genus taxon id'
    if not name:
        return GenusNameDecision(False, '', 'empty_genus_name', taxonomy_evidence)
    prefix_match = re.match('^([kdpcogfs])__', name, flags=re.IGNORECASE)
    if prefix_match:
        prefix = prefix_match.group(1).casefold()
        if prefix != 'g':
            return GenusNameDecision(False, name, f'explicit_non_genus_rank_prefix:{prefix}', taxonomy_evidence)
        name = name[4:].strip()
        if not name:
            return GenusNameDecision(False, '', 'empty_genus_name', taxonomy_evidence)
    exception = EXPLICIT_GENUS_EXCEPTIONS.get(key)
    if exception is not None and name == exception['raw_name']:
        return GenusNameDecision(True, exception['display_name'], exception['reason'], taxonomy_evidence)
    if PLACEHOLDER_RE.search(name):
        term = next((term for term in ('uncultured', 'unclassified', 'unknown', 'unidentified', 'unassigned', 'unresolved', 'uncharacterized', 'unnamed', 'bacterium', 'bacteria') if re.search(f'(?:^|[^a-z0-9]){term}(?:$|[^a-z0-9])', name, re.IGNORECASE)))
        return GenusNameDecision(False, name, f'placeholder_name:{term}', taxonomy_evidence)
    if NUMBERED_PLACEHOLDER_RE.search(name):
        return GenusNameDecision(False, name, 'numbered_placeholder_without_documented_mapping', taxonomy_evidence)
    if GROUP_PLACEHOLDER_RE.search(name):
        return GenusNameDecision(False, name, 'group_placeholder_without_documented_mapping', taxonomy_evidence)
    folded = name.casefold().strip()
    if folded.endswith('ales'):
        return GenusNameDecision(False, name, 'higher_rank_order_name_suffix', taxonomy_evidence)
    if folded.endswith('aceae'):
        return GenusNameDecision(False, name, 'higher_rank_family_name_suffix', taxonomy_evidence)
    return GenusNameDecision(True, name, 'qualified_named_genus', taxonomy_evidence)

def literature_name_for_genus(display_name: object) -> tuple[str, str]:
    name = '' if display_name is None else str(display_name).strip()
    for exception in EXPLICIT_GENUS_EXCEPTIONS.values():
        if name == exception['display_name']:
            return (exception['literature_name'], exception['literature_match_type'])
    return (name, '规范属名对应')
