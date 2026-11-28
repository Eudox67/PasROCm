# Installing PasROCm

The Pascal units are ordinary FPC units; the only part with moving pieces is
the native shim they call into. This page covers the shim, the loader's search
order, and what a release package contains.

## What a package contains

The asset is named `pasrocm-shim-<version>-linux-x86_64-rocm-<line>-<gfx>.tar.gz`,
for example `pasrocm-shim-0.2.0-linux-x86_64-rocm-7.2-gfx1100.tar.gz`. It has no
top-level directory, so unpack it into one:

```bash
mkdir pasrocm-shim
tar xzf pasrocm-shim-0.2.0-linux-x86_64-rocm-7.2-gfx1100.tar.gz -C pasrocm-shim
```

```text
lib/libpasrocm_shim_<gfx>.so   the shim; soname equals the file name
lib/libpasrocm_shim_<gfx>.so.sha256  integrity pin, checked by the loader
include/rocprim_shim.h         the complete exported C surface (154 symbols)
pascal/*.pas                   the units, including the generated ABI pair
manifest.json                  provenance: toolchain, rocPRIM version, claims
SHA256SUMS                     hashes of the files above
INSTALL.md                     package-specific install notes
LICENSE
```

`manifest.json` records the Ubuntu and ROCm coordinates, the GPU target and its
wavefront width, the rocPRIM version the shim was compiled against, the exact
compiler and version string, the library SHA256, and a `validation` block saying
how far the package was proven (see `docs/CI.md`).

## Which download do I need?

| download | contains | use it when |
|---|---|---|
| `pasrocm-shim-<version>-linux-x86_64-rocm-<line>-<gfx>.tar.gz` | `lib/`, `include/`, `pascal/`, `manifest.json`, `SHA256SUMS`, `INSTALL.md`, `LICENSE` | you want the prebuilt library |
| `pasrocm-<version>-src.tar.gz` | units, shim sources, `targets.conf`, `examples/`, `docs/` | you want to build the shim yourself |
| `git clone` | everything, including `ci/` and `.github/` | you are contributing to PasROCm |

The source archive is produced with `git archive`, so it honours
`.gitattributes` and contains no CI. A clone always contains every tracked
file; that is how git works, not a configuration choice.

## Versioning and compatibility

The project version lives in one file: **`VERSION`** at the repository root.
`build.sh` stamps it into the library, `fpmake` reports it, and
`ci/manifest.sh meta` hands it to the release workflow. There is no second copy
to drift.

The first public release was **0.1.0**; the project stays on 0.x until two
things are true:

1. **Recorded hardware evidence for CDNA.** Every gfx9xx package carries
   `validation.gpu_runtime: not-run`: those kernels compile and pass the ABI
   gate, but no MI machine has executed them. `1.0.0` would read as "supported".
2. **The Pascal API has an external consumer.** The `rocprim_*` signatures
   mirror rocPRIM's C ABI and are generated from one specification, so they are
   stable by construction. What is new is everything around them -- the loader's
   exception types, `TShimLoadInfo`, the environment variables, the search order
   -- and those are the parts a second user is most likely to want changed.

**What 1.0.0 will freeze:** the `rocprim_*` signatures, the exception types, and
the loader's environment-variable names.

**What stays free at any version:** new functions, additions to the search
order, which SDK lines are supported, and the shim ABI revision.

The ABI revision is a *separate* number: `PASROCM_ABI_REVISION` in
`src/rocprim/rocprim_shim_abi.inc`. The loader compares it before binding
anything, so a units/library mismatch is a named exception, never a crash. That
is why an ABI change is safe to make even after 1.0 -- it cannot be silent.

Revisions so far:

| revision | change |
|---|---|
| 1 | the initial surface: 7 identity exports plus the rocPRIM primitives |
| 2 | adds `rocprim_bcast_shaped_{float,half,bf16}`, a numpy-rule broadcast binary op -- middle-axis shapes such as `[N,C,H,W] + [1,C,1,1]`, which `rocprim_bcast_op_*` cannot express |

A revision is a whole-surface statement, so it moves for a removed or renamed
symbol as well as an added one: rebuild the units and the library together, and
let the loader say so if they disagree.

Pre-release tags are allowed: `vX.Y.Z-rc.1` publishes the same bytes under a name
that says "not final". The release workflow compares the tag's base version with
`VERSION` and rejects anything else.

## Where the loader looks

On the first rocPRIM call, `rocprim_shim_loader.pas` runs a fixed sequence and
refuses anything that does not belong to this machine:

1. read the device architecture from HIP (`hipGetDeviceProperties`, or
   `PASROCM_EXPECT_GFX` for host-only checks);
2. find and open `libpasrocm_shim_<gfx>.so`;
3. read `pasrocm_shim_target`, `_wavefront_size`, `_rocm_version`,
   `_wavefront_widths_mask`, `_abi_version` and `_build_info` — pure exports, no
   kernels involved;
4. refuse the library if its ABI revision differs from the one the Pascal units
   were generated for, or if the target or the wavefront width disagrees with
   the device;
5. if a `.sha256` sidecar or `PASROCM_SHIM_SHA256` is present, hash the file and
   refuse it on a mismatch;
6. resolve all 154 entry points, and publish them only if every one resolves.

A wrong library therefore raises `EShimIdentityError` naming both targets,
instead of launching kernels with the wrong geometry. There is no nil-function
window: a failure is latched, and every later call repeats it.

| Variable | Meaning |
|---|---|
| `PASROCM_SHIM` | exact file to open; overrides the search, no fallback |
| `PASROCM_SHIM_DIR` | directory holding `libpasrocm_shim_<gfx>.so` |
| `PASROCM_DEVICE` | device index to detect (default `0`) |
| `PASROCM_EXPECT_GFX` | trust this target instead of querying HIP (CI) |
| `PASROCM_EXPECT_ROCM` | require the shim's SDK stamp to start with this; a mismatch is fatal |
| `PASROCM_STRICT_ROCM` | turn the *inferred* SDK-line warning into a fatal error |
| `PASROCM_SHIM_SHA256` | expected hash of the library; overrides the `.sha256` sidecar |

Without `PASROCM_SHIM` or `PASROCM_SHIM_DIR` the loader also looks next to the
executable, in `lib/` above it, in `~/.local/lib/pasrocm`, in
`/usr/local/lib/pasrocm` and `/usr/lib{,64}/pasrocm`, in `./src/rocprim` (a
checkout), and finally by bare file name, so `LD_LIBRARY_PATH` keeps working as
it always did.

`PASROCM_EXPECT_GFX` is also how the loader's tests prove the refusal path
without a second GPU: point `PASROCM_SHIM` at the real library and claim a
different target.

## The ABI specification

The exported surface lives in `src/rocprim/rocprim_shim_abi.inc`. The two units
`rocprim_shim_api.pas` and `rocprim_bindings.pas`, the public header
`rocprim_shim.h` and the linker version script `rocprim_shim.map` are generated
from it and from the C++ definitions; CI rejects a stale copy.

```bash
cd src/rocprim && ./build.sh          # regenerates, then compiles
ci/check-abi.sh                       # exports vs. specification
ci/check-abi.sh --strict              # and nothing else in the table
```

Edit the specification, not the generated files.

## What each SDK line supports

| SDK line | rocPRIM | `rocprim_merge_inplace_int` |
|---|---|---|
| 6.4 | 3.4.x | returns `hipErrorNotSupported` — the primitive does not exist in that rocPRIM |
| 7.2 | 4.2.0 | supported |
| 10.1 | 4.6.0 | supported |

Everything else in the 154-function surface is available on all three lines.
The symbol is always exported, so the gap is visible to the caller at run time
rather than a missing symbol at load time.

`gfx950` (CDNA4) requires ROCm 7.2 or newer: the 6.4 rocPRIM cannot compile for
that architecture (no 128-bit atomics), which is a rocPRIM floor, not a
compiler gap.

## Reading a build log

Every build prints the toolchain it actually found, so the log answers "which
compiler produced this `.so`?" without following symlinks by hand:

```text
== ROCm root : /opt/rocm
== compiler  : /opt/rocm/core-10.1/bin/hipcc  [hipcc]
== compiler v: AMD clang version 24.0.0git (...) (via hipcc)
== HIP ver   : 7.16.26385-0000000
== lib dir   : /opt/rocm/lib
== target    : gfx1100  (wavefront 32)
== output    : /path/to/PasROCm/src/rocprim/libpasrocm_shim_gfx1100.so
...
== Linked against:
 (NEEDED)    Shared library: [libamdhip64.so.7]
== Loads at runtime:
    libamdhip64.so.7 => /opt/rocm/lib/libamdhip64.so.7
== rocprim_* exports: 154
== build info: /path/to/PasROCm/src/rocprim/build-info.env
```

`DRY_RUN=1 ./build.sh` prints that same header without compiling.

## Common failures

| Symptom | Cause | Fix |
|---|---|---|
| `EShimIdentityError: library is gfx942, device is gfx1100` | one library per target; the wrong file was found | set `PASROCM_SHIM` or `PASROCM_SHIM_DIR` |
| `ABI revision mismatch` | Pascal units and shim from different revisions | rebuild both from one checkout |
| `unknown type name 'hipDriverEntryPointQueryResult'` | mixed HIP headers (a copied `hip/` next to the shim) | take the headers only from the selected ROCm install |
| `hipErrorInvalidDevice` on the first kernel | wavefront width mismatch: the library was built for the other width | rebuild with the machine's target from `targets.conf` |
| a `6.4` package refuses `gfx950` | rocPRIM 3.4.x has no CDNA4 atomics | use a 7.2 or 10.1 package |

## Using the library without the shim sources

Point `PASROCM_SHIM_DIR` at the package's `lib/` and compile with the units:

```bash
fpc @pasrocm.cfg program.pas     # in a checkout
export PASROCM_SHIM_DIR=/opt/pasrocm/lib   # with an installed package
```

Nothing links the shim, so the same binary works with any package built for
its GPU target; replacing the package only requires restarting the process.
