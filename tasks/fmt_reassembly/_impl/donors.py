"""Matched donor pools for FMT recipients, with identity-level replicate handling."""
from __future__ import annotations
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from tasks.fmt_reassembly._impl.data import unit_sum

def donor_pool_key(batch: str, sex: str) -> str:
    return f'donor_pool::{batch}::{sex.lower()}'

def build_donor_mapping(metadata, vectors):
    donors = defaultdict(lambda: defaultdict(list))
    recipients = {}
    for row in metadata:
        batch, sex = (row['Treatment_batch'], row['Sex'])
        if row['Participant_type'] == 'Donor':
            donors[batch, sex][row['Participant_ID']].append(row['Sample_ID'])
        elif row['Participant_type'] == 'Recipient' and row['Treatment'] == 'FMT':
            key = row['Participant_ID']
            if key in recipients and recipients[key] != (batch, sex):
                raise ValueError(f'Recipient batch/sex changed: {key}')
            recipients[key] = (batch, sex)
    if not recipients:
        raise ValueError('No FMT recipients')
    pools, audit, matches = ({}, [], [])
    for (batch, sex), identities in sorted(donors.items()):
        pool_id = donor_pool_key(batch, sex)
        identity_vectors = []
        for identity, samples in sorted(identities.items()):
            if not samples or any((sample not in vectors for sample in samples)):
                raise ValueError(f'Missing donor samples: {identity}')
            if any((sample.split('_', 1)[0].rstrip('ab') != identity for sample in samples)):
                raise ValueError(f'Donor sample suffix disagrees with identity: {identity}')
            identity_vectors.append(unit_sum(np.mean([vectors[s] for s in samples], axis=0)))
            for sample in samples:
                audit.append(dict(donor_pool_id=pool_id, treatment_batch=batch, sex=sex, donor_identity=identity, donor_sample_id=sample, replicate_count=len(samples), replicate_weight=1 / len(samples), identity_weight=1 / len(identities)))
        pools[pool_id] = unit_sum(np.mean(identity_vectors, axis=0))
    for person, (batch, sex) in sorted(recipients.items()):
        pool_id = donor_pool_key(batch, sex)
        if pool_id not in pools:
            raise ValueError(f'No matched donor pool: {person}, {batch}, {sex}')
        matches.append(dict(participant_id=person, treatment_batch=batch, sex=sex, donor_pool_id=pool_id, donor_identities='|'.join(sorted(donors[batch, sex]))))
    return (pools, audit, matches)

def write_mapping(directory: Path, audit, matches):
    directory.mkdir(parents=True, exist_ok=True)
    for name, rows in (('donor_identity_audit.csv', audit), ('recipient_donor_mapping.csv', matches)):
        with (directory / name).open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

def recipient_pool_map(matches):
    return {row['participant_id']: row['donor_pool_id'] for row in matches}
