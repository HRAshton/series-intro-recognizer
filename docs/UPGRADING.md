# Upgrade guide

This guide records changes that may affect existing integrations. See the
[release history](https://github.com/HRAshton/series-intro-recognizer/releases)
and the Git tags for individual releases.

## From v1.4.6 to the next release

The existing recognition functions and `Config` remain compatible. CuPy is
still the default backend. No migration is required for callers using the
standard recognition functions.

### Optional VkFFT / OpenCL backend

To select the OpenCL backend, install the optional extra and a suitable OpenCL
driver. PyVkFFT must have OpenCL support.

```bash
pip install "series-intro-recognizer[opencl]"
```

For example, given an iterable of paths:

```python
from series_intro_recognizer.backends.vkfft_backend import VkFFTBackend
from series_intro_recognizer.config import Config
from series_intro_recognizer.processors.audio_files import recognise_from_audio_files_with_backend

backend = VkFFTBackend(device_index=0)
try:
    intervals = recognise_from_audio_files_with_backend(iter(paths), Config(), backend)
finally:
    backend.release_cached_memory()
```

Select the device explicitly for your environment. There is no automatic
fallback between backends. Reuse a backend sequentially and release its cached
memory when finished. FFT implementations can produce different candidate
selections near thresholds, so compare results on representative recordings
before switching production workloads.

Internal modules were reorganized. Imports of private helpers and implementation
details may need updating. Prefer the recognition functions in
`processors.audio_files` and `processors.audio_samples`.

## Older configurations

The earlier configuration change replaced `min_segment_length_sec` and
`max_segment_length_sec` with `min_intro_length_secs` and
`max_intro_length_secs`. The independent `async_correlator_segment_secs`
controls the correlation fragment size and must be no greater than
`min_intro_length_secs`. Set these values explicitly when migrating a custom
configuration from before that change.
