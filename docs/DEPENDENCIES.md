# Dependency maintenance

## audioread

Audio files are read directly with SoundFile. The development test checks that
the file loader does not call `librosa.load`, so the project no longer needs
a direct development dependency on audioread. Librosa may still install it
transitively. Removing it from the environment requires replacing or updating
Librosa as well.

## PyVkFFT

PyVkFFT supplies the OpenCL FFT plans used by the optional VkFFT backend.
Keep it in the `opencl` extra until a replacement has equivalent OpenCL
support and passes the backend comparison tests. The default CuPy backend
does not require this extra. An inactivity warning alone does not establish
that a replacement is compatible.

## Python versions

The CI compatibility matrix is maintained explicitly in `checks.yml`. Renovate
tracks the release workflow's Python version with automerge disabled so a
runtime update can be reviewed against that matrix. The release build uses
the latest version currently tested by CI.
