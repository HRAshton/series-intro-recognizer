"""OpenCL FFT plans and reductions used by the VkFFT backend.

OpenCL dependencies are loaded only when a device is requested.
"""
from importlib import import_module
from typing import Any

import numpy as np
from scipy.fft import next_fast_len  # type: ignore[import-untyped]

from series_intro_recognizer.backends.host_selection import FloatArray

_KERNELS = """
__kernel void multiply(__global float2 *a, __global const float2 *b, int n) {
    int i = get_global_id(0);
    if (i < n) {
        float2 x = a[i], y = b[i];
        a[i] = (float2)(x.x*y.x - x.y*y.y, x.x*y.y + x.y*y.x);
    }
}
__kernel void peaks(__global const float *a, int lo, int hi,
                    __global float *values, __global int *indices) {
    int lid = get_local_id(0), gid = get_global_id(0), step = get_global_size(0);
    __local float v[256]; __local int ix[256];
    float best = -INFINITY; int pos = 2147483647;
    for (int i = lo + gid; i < hi; i += step) {
        float x = a[i];
        if (x > best || (x == best && i < pos)) { best = x; pos = i; }
    }
    v[lid] = best; ix[lid] = pos; barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = get_local_size(0) / 2; s > 0; s >>= 1) {
        if (lid < s) {
            float w = v[lid+s]; int j = ix[lid+s];
            if (w > v[lid] || (w == v[lid] && j < ix[lid])) { v[lid] = w; ix[lid] = j; }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) { values[get_group_id(0)] = v[0]; indices[get_group_id(0)] = ix[0]; }
}
__kernel void batch_peaks(__global const float *a, int stride, int count, __global float *values) {
    int lid = get_local_id(0), row = get_group_id(0);
    __local float v[256]; float best = -INFINITY;
    for (int i = lid; i < count; i += get_local_size(0)) best = fmax(best, a[row * stride + i]);
    v[lid] = best; barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = get_local_size(0) / 2; s > 0; s >>= 1) {
        if (lid < s) v[lid] = fmax(v[lid], v[lid+s]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) values[row] = v[0];
}
"""


def _even_fast_length(length: int) -> int:
    return 2 * int(next_fast_len((length + 1) // 2, real=True))


class _Plan:
    def __init__(self, runtime: 'OpenCLFFT', length: int, batch: int = 1) -> None:
        self.length, self.batch = length, batch
        shape = (length,) if batch == 1 else (batch, length)
        freq_shape = (length // 2 + 1,) if batch == 1 else (batch, length // 2 + 1)
        self.plan = runtime.vkfft(shape=shape, dtype=np.float32, queue=runtime.queue, r2c=True,
                                  inplace=False, axes=None if batch == 1 else (1,))
        self.a = runtime.arrays.empty(runtime.queue, shape, np.float32)
        self.b = runtime.arrays.empty(runtime.queue, shape, np.float32)
        self.out = runtime.arrays.empty(runtime.queue, shape, np.float32)
        self.fa = runtime.arrays.empty(runtime.queue, freq_shape, np.complex64)
        self.fb = runtime.arrays.empty(runtime.queue, freq_shape, np.complex64)


class OpenCLFFT:
    """A reusable OpenCL context with bounded plan storage."""

    def __init__(self, platform_index: int | None, device_index: int) -> None:
        try:
            self.cl: Any = import_module('pyopencl')
            self.arrays: Any = import_module('pyopencl.array')
            self.vkfft: Any = import_module('pyvkfft.opencl').VkFFTApp
        except ImportError as exc:
            raise ImportError('VkFFT backend requires pyopencl and pyvkfft with OpenCL support') from exc
        platforms = self.cl.get_platforms()
        if platform_index is None:
            devices = [d for p in platforms for d in p.get_devices(device_type=self.cl.device_type.GPU)]
        else:
            devices = platforms[platform_index].get_devices()
        if not devices:
            raise RuntimeError('No matching OpenCL device found')
        self.device = devices[device_index]
        self.context = self.cl.Context([self.device])
        self.queue = self.cl.CommandQueue(self.context)
        self.program = self.cl.Program(self.context, _KERNELS).build()
        self.multiply = self.program.multiply
        self.peaks = self.program.peaks
        self.batch_peaks = self.program.batch_peaks
        limits = [self.device.max_work_group_size]
        for kernel in (self.peaks, self.batch_peaks):
            limits.append(kernel.get_work_group_info(self.cl.kernel_work_group_info.WORK_GROUP_SIZE, self.device))
        self.work_group_size = min(256, 1 << (int(min(limits)).bit_length() - 1))
        self.peak_values = self.cl.Buffer(self.context, self.cl.mem_flags.WRITE_ONLY, 1024 * 4)
        self.peak_indices = self.cl.Buffer(self.context, self.cl.mem_flags.WRITE_ONLY, 1024 * 4)
        self.host_values = np.empty(1024, dtype=np.float32)
        self.host_indices = np.empty(1024, dtype=np.int32)
        self.async_plan: _Plan | None = None
        self.sync_plan: _Plan | None = None

    def _upload(self, dest: Any, values: FloatArray) -> None:
        self.cl.enqueue_fill_buffer(self.queue, dest.data, np.float32(0), 0, dest.nbytes)
        self.cl.enqueue_copy(self.queue, dest.data, np.ascontiguousarray(values), is_blocking=True)

    def _multiply(self, plan: _Plan) -> None:
        n = plan.fa.size
        self.multiply(self.queue, (n,), None, plan.fa.data, plan.fb.data, np.int32(n))
        plan.plan.ifft(plan.fa, plan.out)

    def _get_async_plan(self, required: int, rate: int) -> _Plan:
        # Reuse a slightly larger transform across bucket boundaries. Avoid
        # retaining a much larger plan after an unusually long recording.
        too_large = self.async_plan is not None and self.async_plan.length > max(required * 5 // 4,
                                                                                 required + rate * 10)
        if self.async_plan is None or self.async_plan.length < required or too_large:
            # Leave one second of headroom, then choose a fast FFT length.
            # Rounding up to a fixed time bucket can select a much larger FFT.
            length = _even_fast_length(required + max(2, rate))
            self.queue.finish()
            self.async_plan = None
            self.async_plan = _Plan(self, length)
        return self.async_plan

    def async_correlations(self, a: FloatArray, b: FloatArray, size: int, rate: int) -> FloatArray:
        plan = self._get_async_plan(len(b) + size - 1, rate)
        self._upload(plan.b, b)
        plan.plan.fft(plan.b, plan.fb)
        starts = np.arange((len(a) + size - 1) // size) * size
        rows = np.empty((len(starts), 3), dtype=np.float32)
        for i, start in enumerate(starts):
            fragment = a[start:start + size]
            if len(fragment) < size:
                # Preserve the existing CuPy indexing behavior for the trailing window.
                fragment = np.concatenate((fragment, a[:size - len(fragment)]))
            self._upload(plan.a, fragment[::-1])
            plan.plan.fft(plan.a, plan.fa)
            self._multiply(plan)
            self.peaks(self.queue, (1024 * self.work_group_size,), (self.work_group_size,),
                       plan.out.data, np.int32(size - 1), np.int32(len(b)),
                       self.peak_values, self.peak_indices)
            self.cl.enqueue_copy(self.queue, self.host_values, self.peak_values)
            self.cl.enqueue_copy(self.queue, self.host_indices, self.peak_indices).wait()
            peak = np.max(self.host_values)
            position = int(np.min(self.host_indices[self.host_values == peak])) - size + 1
            rows[i] = start, position, peak
        return rows

    def sync_correlations(self, a: FloatArray, b: FloatArray, size: int) -> FloatArray:
        count = len(a) // size
        result = np.empty((count, 2), dtype=np.float32)
        if not count:
            return result
        length, batch = _even_fast_length(2 * size - 1), 32
        if self.sync_plan is None or self.sync_plan.length != length:
            self.queue.finish()
            self.sync_plan = None
            self.sync_plan = _Plan(self, length, batch)
        plan = self.sync_plan
        x = np.zeros((batch, length), dtype=np.float32)
        y = np.zeros_like(x)
        peaks = np.empty(batch, dtype=np.float32)
        for start in range(0, count, batch):
            used = min(batch, count - start)
            lo, hi = start * size, (start + used) * size
            for source, dest, reverse in ((a, x, False), (b, y, True)):
                fragments = source[lo:hi].reshape(used, size)
                centered = fragments - np.mean(fragments, axis=1, keepdims=True)
                std = np.std(fragments, axis=1, keepdims=True)
                normalized = np.divide(centered, std, out=np.zeros_like(centered), where=std > 1e-8)
                dest[:used, :size] = normalized[:, ::-1] if reverse else normalized
            self.cl.enqueue_copy(self.queue, plan.a.data, x, is_blocking=True)
            self.cl.enqueue_copy(self.queue, plan.b.data, y, is_blocking=True)
            plan.plan.fft(plan.a, plan.fa)
            plan.plan.fft(plan.b, plan.fb)
            self._multiply(plan)
            self.batch_peaks(self.queue, (batch * self.work_group_size,), (self.work_group_size,),
                             plan.out.data, np.int32(length),
                             np.int32(2 * size - 1), self.peak_values)
            self.cl.enqueue_copy(self.queue, peaks, self.peak_values).wait()
            result[start:start + used, 0] = np.arange(start, start + used) * size
            result[start:start + used, 1] = peaks[:used]
        return result

    def release(self) -> None:
        self.queue.finish()
        self.async_plan = self.sync_plan = None
