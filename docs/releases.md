# Release notes

What changed in each release, and what a consumer has to do about it. Every
section names the **ABI revision** of the interface and an **action**, because
"must I rebuild?" is the only question here that costs anyone time. Formatting,
test hygiene and doc wording that change nothing for a caller do not belong in
this file.

`## Unreleased` is renamed to `## vX.Y.Z` in the commit that bumps `VERSION`.
The release workflow refuses a tag with no matching section, so the two cannot
drift, and the section becomes the opening of that release's notes — the tables
after it describe the bytes, this describes the release.

## Unreleased

**ABI revision 2.** Action: rebuild the shim and the units together. The loader
refuses a library whose revision differs from the one its units were generated
for, so a half-upgrade is a named exception rather than a wrong answer.

### Added

- `rocprim_bcast_shaped_{float,half,bf16}` — a broadcast binary op that honours
  per-axis extents, so `[N,C,H,W] + [1,C,1,1]` (a convolution's bias) gives one
  value per channel row. `rocprim_bcast_op_*` wraps the small operand's flat
  index and is right only for a trailing-suffix broadcast; both are exported,
  and the cyclic one stays the fast path for the suffix case.

### Fixed

- The loader's SHA256 check no longer needs `fpsha256`, so it runs on a stock
  FPC installation instead of only on one that ships it.

### Changed

- Every example program compiles, and each carries a header saying what it
  demonstrates. `int128_t` is usable from Pascal.
- `cmem` is named conditionally in the docs' program template, so a heaptrc
  (`-gh`) build and a release build share one source file.

## v0.1.1

**ABI revision 1.** Action: none beyond swapping the package.

### Fixed

- `build.sh` finds the compiler on a minimal ROCm 10.1 install, which ships
  `amdclang++` without `hipcc`. Tarball users on that layout could not build.

## v0.1.0

**ABI revision 1.** First public release: the bindings for the ROCm libraries,
the rocPRIM shim with its identity-checked loader, and the package format
(per-target archives, `manifest.json` provenance, `SHA256SUMS`).
