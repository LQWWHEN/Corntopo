"""Inventory same-eye repeat CUR acquisitions without exporting identifiers."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
import hashlib
from pathlib import PureWindowsPath

import numpy as np

from corn_topo_dataset import convert_radius_to_curvature, parse_sections, parse_stacked_matrices
from patient_cv import _value

from geometry import CENTER_COLUMNS, GRID_SIZE, SPACING_MM


ARCHIVE_FOLDERS = ('batch2', 'batch3', 'batch3_split', 'pre-op', 'post-op')


def identities(id_data):
    identifier = _value(id_data['PatientID'])
    if identifier:
        yield ('id', identifier)
    birth, first, last = (_value(id_data[key]) for key in ('DateOfBirth', 'FirstName', 'LastName'))
    if birth and first and last:
        yield ('name_dob', birth, first, last)


@dataclass
class Scan:
    path: object
    group: int
    eye: str
    timestamp: datetime
    device: str
    phase: str | None
    center: np.ndarray
    thinnest: np.ndarray
    pupil: np.ndarray

    @property
    def eye_day(self):
        return self.group, self.eye, self.timestamp.date()


def positions(metadata, section, fields, units_to_mm=1.0):
    return np.asarray([metadata.get(section, {}).get(field) for field in fields], dtype=float) * units_to_mm


def paired_identities(frame, groups):
    group_aliases = defaultdict(set)
    source = defaultdict(set)
    for row in frame.to_dict('records'):
        for phase in ('pre', 'post'):
            person = {field: row[f'{phase}_PATIENT_{field}'] for field in
                      ('PatientID', 'DateOfBirth', 'FirstName', 'LastName')}
            group = groups[row['label_index']]
            for key in identities(person):
                group_aliases[key].add(group)
            name = PureWindowsPath(row[f'{phase}_source_file']).name.casefold()
            source[name].add((group, phase))
    return group_aliases, source


def inventory(archive_root, frame, groups):
    group_aliases, known_source = paired_identities(frame, groups)
    by_acquisition = defaultdict(list)
    digests = set()
    counts = Counter()
    # Favor curated source folders when byte-identical copies are available.
    for folder in ('batch3_split', 'pre-op', 'post-op', 'batch2', 'batch3'):
        for path in sorted((archive_root / folder).rglob('*')):
            if not path.is_file() or not path.name.casefold().endswith('_cur.csv'):
                continue
            counts['cur_files_found'] += 1
            if path.name.casefold().startswith('ignore_'):
                counts['flagged_file_copies'] += 1
                continue
            digest = hashlib.sha256(path.read_bytes()).digest()
            if digest in digests:
                counts['byte_identical_file_copies'] += 1
                continue
            digests.add(digest)
            metadata = parse_sections(path)
            patient = metadata.get('PATIENT', {})
            linked = set().union(*(group_aliases[key] for key in identities(patient)))
            source_rows = known_source[path.name.casefold()]
            if not linked or len(linked) != 1 or any(group not in linked for group, _ in source_rows):
                counts['unlinked_or_ambiguous_unique_cur'] += 1
                continue
            group = next(iter(linked))
            phases = {phase for _, phase in source_rows}
            folder_phase = {'pre': 'pre', 'post': 'post', 'pre-op': 'pre', 'post-op': 'post'}.get(path.parent.name)
            if folder_phase:
                phases.add(folder_phase)
            if len(phases) > 1:
                counts['ambiguous_phase_unique_cur'] += 1
                continue
            exam = metadata['EXAMINATION']
            device = _value(metadata['SYSTEM'].get('SerialNo'))
            eye = str(patient.get('Eye', '')).upper()
            try:
                timestamp = datetime.strptime(f"{exam['Date']} {exam['Time']}", '%d-%m-%Y %H:%M:%S')
            except (KeyError, ValueError):
                counts['unusable_timestamp_unique_cur'] += 1
                continue
            if not device or eye not in {'OD', 'OS'}:
                counts['unusable_eye_or_device_unique_cur'] += 1
                continue
            scan = Scan(path, group, eye, timestamp, device, next(iter(phases), None),
                        positions(metadata, 'CORNEA EDGE', CENTER_COLUMNS),
                        positions(metadata, 'GENERAL DATA', ('Pachy Min X', 'Pachy Min Y')),
                        positions(metadata, 'PUPIL', ('XPupil', 'YPupil'), 0.001))
            by_acquisition[(group, eye, timestamp, device)].append(scan)

    counts['distinct_matched_acquisition_keys'] = len(by_acquisition)
    counts['conflicting_export_acquisition_keys'] = sum(len(scans) > 1 for scans in by_acquisition.values())
    days = defaultdict(list)
    for scans in by_acquisition.values():
        if len(scans) == 1:
            scan = scans[0]
            days[scan.eye_day].append(scan)
    pairs = []
    for scans in days.values():
        if len(scans) < 2:
            continue
        counts['matched_eye_days_with_multiple_acquisitions'] += 1
        phases = {scan.phase for scan in scans if scan.phase}
        if len(phases) != 1:
            counts['excluded_ambiguous_eye_days'] += 1
            continue
        scans.sort(key=lambda scan: scan.timestamp)
        for first, second in zip(scans, scans[1:]):
            if first.device != second.device or not timedelta(0) < second.timestamp - first.timestamp <= timedelta(minutes=30):
                continue
            pairs.append((first, second))
            break
    counts['eligible_repeat_pairs'] = len(pairs)
    return pairs, dict(counts)


def curvature_maps(path):
    surfaces = {'FRONT', 'BACK'}
    matrices = [matrix for matrix in parse_stacked_matrices(path) if matrix['name'] in surfaces]
    convert_radius_to_curvature(matrices, target_names=surfaces)
    axis = (np.arange(GRID_SIZE) - GRID_SIZE // 2) * SPACING_MM
    for matrix in matrices:
        np.testing.assert_allclose(matrix['x_coords'], axis, atol=1e-12, rtol=0)
        np.testing.assert_allclose(matrix['y_coords'], axis[::-1], atol=1e-12, rtol=0)
    maps = {matrix['name']: matrix['curvature'].astype(np.float32) for matrix in matrices}
    if set(maps) != surfaces:
        raise ValueError('Repeat acquisition is missing a curvature surface')
    return maps
