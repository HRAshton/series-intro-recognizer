# Series Intro Recognizer

Detailed documentation is available at [Wiki](https://github.com/HRAshton/series-intro-recognizer/wiki).
For version-to-version changes, see the [upgrade guide](https://github.com/HRAshton/series-intro-recognizer/blob/master/docs/UPGRADING.md).

Comparing episodes of a series to find the opening/endings of the series.

This library receives a list of episodes, extracts the audio features of each
episode and compares them to find the common part of the series.

To reduce the number of comparisons, the library compares 4 sequential episodes.
The number of episodes to be compared can be changed in configuration.

## Installation

The project uses Cupy. It supports both Cuda and AMD GPUs. Please refer to
the [Cupy installation guide](https://docs.cupy.dev/en/stable/install.html)
to install the correct version for your system.

```bash
pip install series-intro-recognizer
```

## Options

### Input options:

- Iterator of audio samples (numpy ndarrays), offset and duration
- Iterator of audio files
- Iterator of audio files, offset and duration

Offset and duration are used to extract the audio features of the episodes and
can be None. If None, the whole audio will be used.

WARN: See the warning #1 in the Usage section.

### Output:

- List of intervals of the same fragment in the episodes

To find an opening, pass the first minutes (e.g. 5 minutes) of the episodes.
To find an ending, pass the last minutes (e.g. 5 minutes) of the episodes.

WARN: See the warning #2 in the Usage section.

### Configuration:

Every call of methods should pass a configuration object. Feel free to just pass
the default configuration.

The configuration object has the following fields:

- rate: Audio sample rate.
- min_segment_length_sec: Minimum length of the intro in seconds.
- max_segment_length_sec: Maximum length of the intro in seconds.
- precision_secs: Precision of the correlation in seconds.
- min_confirming_episodes: Minimum number of other episodes supporting an interval.
  The default is 1, which preserves the original aggregation. With a value of 2
  or more, both boundaries must agree within `precision_secs / 2` across the
  confirming matches. An episode without enough confirmations returns NaN boundaries.
- series_window: Number of sequential audio samples to be matched with each other.
- offset_searcher__sequential_secs: Number of sequential 'non-intro' seconds
  that signal the end of the intro.
- adjustment_threshold: Threshold for adjusting the borders of the intro.
- adjustment_threshold_secs: Threshold for adjusting the borders of the intro to
  the borders of the audio.
- save_intermediate_results: Save the correlation results.

## Important warnings

**WARNING #1**: Do not pass the whole episodes, it will take a long time to process
and the results will not be accurate (in this case, the library will find the
intro or outro, depending on which part is longer).

**WARNING #2**: If you use recognise_from_audio_files_with_offsets and offsets
are provided, the library WILL NOT add it to the output intervals.
Please, add it manually.

**WARNING #3**: There is a well-known memory leak in sklearn. You will see a warning
when running the app. The memory leak should not be a problem for a short run,
but it is recommended to add `OMP_NUM_THREADS=1` to the environment variables.

## Usage

You can find other examples in the tests/processors folder.

To find the opening of a series by audio paths:

```python
cfg = Config()
files = [f'assets/audio_files/{i}.wav' for i in paths]
recognised = recognise_from_audio_files(files, cfg)
# Returns a list of intervals
# [(start=0.25, end=30.25), (start=0.20, end=30.20), ...]
```

To find the opening of a series by audio samples:

```python
def some_audio_loading_function() -> np.ndarray:
    return np.random.rand(1000)


cfg = Config()
samples = map(lambda _: (some_audio_loading_funciton(), None, None), range(10))
recognised = recognise_from_audio_samples(samples, cfg)
# Returns a list of intervals
# [(start=0.25, end=30.25), (start=0.20, end=30.20), ...]
```

To find the ending of a series by audio paths, analysing intervals
from 1 to 35 seconds:

```python
cfg = Config()
files = [(f'assets/audio_files/{i}.wav', 2, 30) for i in paths]
recognised = recognise_from_audio_files(files, cfg)
# Returns a list of intervals
# [(start=0, end=28.25), (start=0, end=28.20), ...]
```

### VkFFT / OpenCL backend

CuPy remains the default. To use an OpenCL GPU, install the optional dependencies
with `pip install ".[opencl]"` and an OpenCL driver for the device. PyVkFFT must
be built with OpenCL support on platforms without a suitable wheel.

```python
from series_intro_recognizer.backends.vkfft_backend import VkFFTBackend
from series_intro_recognizer.config import Config
from series_intro_recognizer.processors.audio_files import recognise_from_audio_files_with_backend

# Select the platform and device shown by pyopencl.get_platforms().
backend = VkFFTBackend(platform_index=1, device_index=0)
print(backend.device_name)
intervals = recognise_from_audio_files_with_backend(iter(paths), Config(), backend)
```

Without `platform_index`, `device_index` selects a GPU from the list of GPUs
across all platforms. Backend instances own an OpenCL queue and should be used
sequentially. VkFFT plans and their device buffers are retained across series
while the same backend instance is reused. Call `backend.release_cached_memory()`
to release them when finished. `recognise_from_audio_files_with_offsets_and_backend` also accepts
cropped inputs, with offsets relative to the crop as in the default API.

To compare with CuPy on local WAV files, run
`python -m scripts.compare_backends --platform 1 --series 1201,1203 --episodes 3`.
Use `--save-reference baseline.json` to save the live CuPy results, then
`--reference baseline.json` to reuse them. References and resumed reports
require the same ordered WAV files and contents. Older references without
fingerprints must be regenerated. Use `--out report.json --resume` to resume
an interrupted comparison with the same inputs.
Set `SIR_TEST_OPENCL=1` and optionally `SIR_OPENCL_PLATFORM` to enable the
device-dependent OpenCL tests. The comparison reports boundary differences above
1 ms. Numerical differences between FFT implementations can affect candidate
selection, so validate on your own reference set before using this backend for
production processing.

## Development & Contributing

### Quality Standards

The project enforces strict code quality checks:

- **Type Checking**: All code must pass `mypy` in strict mode with 100% type coverage
- **Test Coverage**: Minimum 80% test coverage is required (enforced in CI/CD)
- **Unit Tests**: All new features must include unit tests
- **Code Style**: Code must pass ruff linting checks

### Running Tests Locally

```bash
# Run all tests with coverage report
pytest --cov=series_intro_recognizer --cov-report=html tests/
```

```bash
# Run type checking
mypy --strict series_intro_recognizer tests
```

### Coverage Reports

Coverage reports are automatically generated and commented on pull requests. The project maintains an 80% minimum coverage threshold. Coverage reports can be:

- Viewed in CI/CD workflow runs
- Downloaded from codecov
- Generated locally using `pytest --cov=series_intro_recognizer --cov-report=html tests/`

### Pull Request Requirements

All pull requests must:

1. Pass all automated checks (tests, type checking, linting)
2. Maintain or improve the current test coverage (minimum 80%)
3. Include type hints for all new functions/methods
4. Have meaningful commit messages

## GPU CI runner

See [the GPU runner guide](scripts/runner/README.md) for Podman setup,
restarting after reboot, and registration or image updates.
