"""Compare CuPy and VkFFT recognition on read-only local WAV files."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

from series_intro_recognizer.config import Config
from series_intro_recognizer.processors.audio_files import _load
from series_intro_recognizer.processors.audio_samples import (
    recognise_from_audio_samples,
    recognise_from_audio_samples_with_backend,
)


def file_identity(path: Path) -> dict[str, object]:
    """Identify the actual input bytes, independent of the library's location."""
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return {'name': path.name, 'size': path.stat().st_size, 'sha256': digest}


def require_same_inputs(record: dict[str, Any], identities: list[dict[str, object]]) -> None:
    if record.get('inputs') != identities:
        raise ValueError('Saved inputs differ or lack fingerprints; regenerate the saved results')


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('D:/AnimeLibrary'))
    parser.add_argument('--series', default='1201,1203')
    parser.add_argument('--kinds', default='ed,op')
    parser.add_argument('--episodes', type=int, default=3)
    parser.add_argument('--platform', type=int, default=None)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--reference', type=Path, help='Fingerprint-bearing reference from --save-reference')
    parser.add_argument('--save-reference', type=Path, help='Save live CuPy results for these exact inputs')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.episodes < 2:
        parser.error('--episodes must be at least 2')
    if args.resume and (not args.out or not args.out.exists()):
        parser.error('--resume requires an existing --out file')
    if args.reference and args.save_reference:
        parser.error('--save-reference requires a live CuPy run')
    if args.save_reference and args.resume:
        parser.error('--save-reference cannot be combined with --resume')
    if args.out and args.save_reference and args.out.resolve() == args.save_reference.resolve():
        parser.error('--out and --save-reference must be different files')
    if args.reference and args.out and args.reference.resolve() == args.out.resolve():
        parser.error('--out cannot overwrite --reference')

    reference: dict[tuple[str, str], dict[str, Any]] = {}
    reference_id = 'live CuPy'
    if args.reference:
        raw = args.reference.read_bytes()
        reference_id = hashlib.sha256(raw).hexdigest()
        saved_reference = json.loads(raw)
        if not isinstance(saved_reference, dict) or saved_reference.get('format') != 1:
            parser.error('Reference lacks input fingerprints; regenerate with --save-reference')
        reference = {(r['kind'], r['series']): r for r in saved_reference['cases']}

    cases: list[dict[str, Any]] = []
    report: dict[str, Any] = {'format': 1, 'reference': reference_id, 'cases': cases}
    if args.resume:
        saved = json.loads(args.out.read_text(encoding='utf-8'))
        if saved.get('format') != 1 or saved.get('reference') != reference_id:
            parser.error('Saved report has a different format or reference')
        cases.extend(saved['cases'])

    jobs = []
    for kind in args.kinds.split(','):
        if kind not in ('ed', 'op'):
            parser.error(f'Unknown kind {kind}')
        for sid in args.series.split(','):
            files = sorted((args.root / f'audio_{kind}_6min' / sid).glob('*.wav'),
                           key=lambda p: int(p.stem.split('_')[0]))[:args.episodes]
            if len(files) < 2:
                parser.error(f'{kind} {sid}: at least two WAV files are required')
            identities = [file_identity(p) for p in files]
            previous = next((c for c in cases if (c['kind'], c['series']) == (kind, sid)), None)
            try:
                if previous is not None:
                    require_same_inputs(previous, identities)
                if args.reference:
                    if (kind, sid) not in reference:
                        raise ValueError('No reference for this series and kind')
                    require_same_inputs(reference[kind, sid], identities)
            except ValueError as exc:
                parser.error(f'{kind} {sid}: {exc}')
            if previous is None:
                jobs.append((kind, sid, files, identities))

    from series_intro_recognizer.backends.vkfft.backend import VkFFTBackend

    start = time.perf_counter()
    backend = VkFFTBackend(args.platform, args.device)
    report['device'] = backend.device_name
    report['init_seconds'] = time.perf_counter() - start
    if args.resume and saved.get('device') != backend.device_name:
        parser.error('Saved report has a different device')
    reference_cases = []
    try:
        for kind, sid, files, identities in jobs:
            cfg = Config.preset_anime_ending() if kind == 'ed' else Config.preset_anime_opening()
            audio = [_load(p, None, None, cfg) for p in files]
            if args.reference:
                record = reference[kind, sid]
                if len(record['results']) != len(files):
                    parser.error('Reference result count differs from input count')
                cuda = [tuple(float(v) if v is not None else math.nan for v in r)
                        for r in record['results']]
                cuda_seconds = record['seconds']
            else:
                start = time.perf_counter()
                cuda = [tuple(row) for row in recognise_from_audio_samples(iter(audio), cfg)]
                cuda_seconds = time.perf_counter() - start
            start = time.perf_counter()
            opencl = recognise_from_audio_samples_with_backend(iter(audio), cfg, backend)
            opencl_seconds = time.perf_counter() - start
            if len(cuda) != len(files) or len(opencl) != len(files):
                raise ValueError('Recognition result count differs from input count')
            differences = []
            for path, old, new in zip(files, cuda, opencl):
                old_valid = math.isfinite(old[0]) and math.isfinite(old[1])
                new_valid = math.isfinite(new.start) and math.isfinite(new.end)
                if old_valid != new_valid or (old_valid and max(abs(old[0]-new.start), abs(old[1]-new.end)) > .001):
                    differences.append({'file': path.name, 'cupy': list(old) if old_valid else None,
                                        'vkfft': list(new) if new_valid else None})
            case = {'kind': kind, 'series': sid, 'episodes': len(files), 'inputs': identities,
                    'cupy_seconds': cuda_seconds, 'vkfft_seconds': opencl_seconds, 'differences': differences}
            cases.append(case)
            reference_cases.append({'kind': kind, 'series': sid, 'inputs': identities, 'seconds': cuda_seconds,
                                    'results': [[float(v) if math.isfinite(v) else None for v in row] for row in cuda]})
            print(json.dumps(case, allow_nan=False), flush=True)
            if args.out:
                write_json(args.out, report)
    finally:
        backend.release_cached_memory()
    if args.save_reference:
        write_json(args.save_reference, {'format': 1, 'cases': reference_cases})
    print(f"OpenCL device: {report['device']}; initialization: {report['init_seconds']:.2f}s", flush=True)


if __name__ == '__main__':
    main()
