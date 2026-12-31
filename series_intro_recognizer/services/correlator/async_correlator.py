import cupy as cp  # type: ignore
from cupyx.scipy.fft import next_fast_len  # type: ignore

from series_intro_recognizer.config import Config
from series_intro_recognizer.helpers.telemetry import telemetry
from series_intro_recognizer.tp.tp import GpuFloatArray, GpuStack, GpuFloat


def _correlation_with_async_moving_window(audio1: GpuFloatArray,
                                          audio2: GpuFloatArray,
                                          cfg: Config) -> GpuStack[GpuFloat, GpuFloat, GpuFloat]:
    if cp.get_array_module(audio1) != cp or cp.get_array_module(audio2) != cp:
        raise ValueError('audios must be on GPU')

    if audio1.size == 0 or audio2.size == 0:
        raise ValueError('audios must not be empty')

    size = cfg.min_segment_length_beats
    # Ignore an incomplete tail. CuPy wraps out-of-bounds integer indices.
    num_fragments = audio1.size // size
    if num_fragments == 0:
        return cp.empty((0, 3), dtype=cp.float32)
    indices = cp.arange(num_fragments) * size
    fragments = audio1[indices[:, None] + cp.arange(size)]

    # The second audio has the same FFT for every fragment. Match the padding
    # and convolution order used by CuPy's correlate.
    nfft = next_fast_len(audio2.size + size - 1) if audio2.size >= size else None
    spectrum = cp.fft.rfft(audio2, n=nfft) if nfft is not None else None
    positions, peaks = [], []
    for fragment in fragments:
        if spectrum is None:
            corr = cp.correlate(audio2, fragment, mode='valid')
        else:
            product = spectrum * cp.fft.rfft(fragment[::-1], n=nfft)
            corr = cp.fft.irfft(product, n=nfft)[size - 1:audio2.size]
        positions.append(cp.argmax(corr))
        peaks.append(cp.max(corr))
        del corr
        if spectrum is not None:
            del product

    offsets = cp.stack((indices, cp.stack(positions), cp.stack(peaks)), axis=-1, dtype=cp.float32)

    return offsets


def correlation_with_async_moving_window(audio1: GpuFloatArray,
                                         audio2: GpuFloatArray,
                                         cfg: Config) -> GpuStack[GpuFloat, GpuFloat, GpuFloat]:
    """
    Correlates complete fragments of audio1 with audio2. An incomplete trailing
    fragment is skipped. Returns rows (offset1, offset2, corr) for each fragment.
    :param audio1: ndarray with audio
    :param audio2: ndarray with audio
    :param cfg: configuration
    :return: list of tuples (offset1, offset2, corr),
                where offset1 - offset in audio1,
                      offset2 - offset in audio2,
                      corr - correlation coefficient
    """
    with telemetry.measure('async_correlator'):
        return _correlation_with_async_moving_window(audio1, audio2, cfg)
