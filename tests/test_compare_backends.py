from pathlib import Path

import numpy as np
import pytest

from scripts import compare_backends
from scripts.compare_backends import file_identity, require_same_inputs
from series_intro_recognizer.tp.interval import Interval


def test_comparison_rejects_changed_content_with_same_name_and_size(tmp_path: Path) -> None:
    path = tmp_path / '1.wav'
    path.write_bytes(b'abc')
    saved = {'inputs': [file_identity(path)]}
    require_same_inputs(saved, [file_identity(path)])
    path.write_bytes(b'xyz')
    with pytest.raises(ValueError, match='Saved inputs differ'):
        require_same_inputs(saved, [file_identity(path)])


def test_comparison_requires_exact_order_and_set(tmp_path: Path) -> None:
    first, second = tmp_path / '1.wav', tmp_path / '2.wav'
    first.write_bytes(b'a')
    second.write_bytes(b'b')
    identities = [file_identity(first), file_identity(second)]
    saved = {'inputs': identities}
    for other in (identities[:1], identities[::-1], []):
        with pytest.raises(ValueError):
            require_same_inputs(saved, other)
    with pytest.raises(ValueError):
        require_same_inputs({}, identities)


def test_saved_reference_and_resume_validate_the_selected_episodes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from series_intro_recognizer.backends.vkfft import backend as backend_module

    folder = tmp_path / 'audio_ed_6min' / '1201'
    folder.mkdir(parents=True)
    for i in range(1, 4):
        (folder / f'{i}.wav').write_bytes(bytes([i]))

    class FakeBackend:
        device_name = 'test device'

        def __init__(self, *args: object) -> None:
            pass

        def release_cached_memory(self) -> None:
            pass

    monkeypatch.setattr(backend_module, 'VkFFTBackend', FakeBackend)
    monkeypatch.setattr(compare_backends, '_load', lambda *args: np.ones(2))
    monkeypatch.setattr(compare_backends, 'recognise_from_audio_samples',
                        lambda audio, cfg: [Interval(1, 2) for _ in audio])
    monkeypatch.setattr(compare_backends, 'recognise_from_audio_samples_with_backend',
                        lambda audio, cfg, backend: [Interval(1, 2) for _ in audio])
    reference, report = tmp_path / 'reference.json', tmp_path / 'report.json'
    args = ['compare', '--root', str(tmp_path), '--series', '1201', '--kinds', 'ed', '--episodes', '3']
    monkeypatch.setattr(sys, 'argv', args + ['--save-reference', str(reference), '--out', str(report)])
    compare_backends.main()
    monkeypatch.setattr(sys, 'argv', args + ['--out', str(report), '--resume'])
    compare_backends.main()
    monkeypatch.setattr(sys, 'argv', args[:-1] + ['2', '--reference', str(reference)])
    with pytest.raises(SystemExit):
        compare_backends.main()
    (folder / '2.wav').write_bytes(b'changed')
    monkeypatch.setattr(sys, 'argv', args + ['--out', str(report), '--resume'])
    with pytest.raises(SystemExit):
        compare_backends.main()
