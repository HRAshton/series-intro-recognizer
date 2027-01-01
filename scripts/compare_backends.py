"""Compare CuPy and VkFFT recognition on read-only local WAV files."""
import argparse
import json
import math
import time
from pathlib import Path

from series_intro_recognizer.backends.vkfft_backend import VkFFTBackend
from series_intro_recognizer.config import Config
from series_intro_recognizer.processors.audio_files import _load
from series_intro_recognizer.processors.audio_samples import (
    recognise_from_audio_samples, recognise_from_audio_samples_with_backend,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('D:/AnimeLibrary'))
    parser.add_argument('--series', default='1201,1203')
    parser.add_argument('--kinds', default='ed,op')
    parser.add_argument('--episodes', type=int, default=3)
    parser.add_argument('--platform', type=int, default=None)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--reference', type=Path,
                        help='Use saved baseline results from benchmark_correlators instead of running CuPy')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--resume', action='store_true', help='Keep completed cases from --out for the same inputs')
    args = parser.parse_args()
    if args.resume and (not args.out or not args.out.exists()):
        parser.error('--resume requires an existing --out file')
    reference = {}
    if args.reference:
        records = json.loads(args.reference.read_text(encoding='utf-8'))
        for record in records:
            if record['variant'] == 'baseline':
                reference[record['kind'], str(record['series'])] = record
    start = time.perf_counter()
    backend = VkFFTBackend(args.platform, args.device)
    init_seconds = time.perf_counter() - start
    report: dict[str, object] = {'device': backend.device_name, 'init_seconds': init_seconds,
                                 'reference': str(args.reference) if args.reference else 'live CuPy', 'cases': []}
    cases: list[dict[str, object]] = []
    report['cases'] = cases
    if args.resume:
        saved = json.loads(args.out.read_text(encoding='utf-8'))
        if saved['device'] != backend.device_name or saved['reference'] != report['reference']:
            parser.error('Saved report has a different device or reference')
        cases.extend(saved['cases'])
    completed = {(c['kind'], c['series'], c['episodes']) for c in cases}
    for kind in args.kinds.split(','):
        if kind not in ('ed', 'op'):
            raise ValueError(f'Unknown kind {kind}')
        cfg = Config.preset_anime_ending() if kind == 'ed' else Config.preset_anime_opening()
        for sid in args.series.split(','):
            files = sorted((args.root / f'audio_{kind}_6min' / sid).glob('*.wav'),
                           key=lambda p: int(p.stem.split('_')[0]))[:args.episodes]
            if len(files) < 2:
                continue
            if (kind, sid, len(files)) in completed:
                continue
            audio = [_load(p, None, None, cfg) for p in files]
            if args.reference:
                record = reference[kind, sid]
                by_episode = {r['episode']: r['actual'] for r in record['results']}
                cuda = [tuple(float(v) if v is not None else math.nan
                              for v in by_episode[int(p.stem.split('_')[0])]) for p in files]
                cuda_seconds = record['seconds']
            else:
                start = time.perf_counter()
                cuda = recognise_from_audio_samples(iter(audio), cfg)
                cuda_seconds = time.perf_counter() - start
            start = time.perf_counter()
            opencl = recognise_from_audio_samples_with_backend(iter(audio), cfg, backend)
            opencl_seconds = time.perf_counter() - start
            differences = []
            for path, old, new in zip(files, cuda, opencl):
                old_valid = math.isfinite(old[0]) and math.isfinite(old[1])
                new_valid = math.isfinite(new.start) and math.isfinite(new.end)
                if old_valid != new_valid or (old_valid and max(abs(old[0]-new.start), abs(old[1]-new.end)) > .001):
                    differences.append({'file': path.name, 'cupy': list(old) if old_valid else None,
                                        'vkfft': list(new) if new_valid else None})
            case = dict(kind=kind, series=sid, episodes=len(files), cupy_seconds=cuda_seconds,
                        vkfft_seconds=opencl_seconds, differences=differences)
            cases.append(case)
            print(json.dumps(case), flush=True)
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'OpenCL device: {backend.device_name}; initialization: {init_seconds:.2f}s', flush=True)


if __name__ == '__main__':
    main()
