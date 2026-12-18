# tinyexr (vendored, unchanged)

From https://github.com/syoyo/tinyexr tag v1.0.9 (raw files, 2026-12-18, issue 144, owner's decision 3); the last
single-header release (v1.0.13 needs further headers):
- tinyexr.h (BSD 3-Clause; the notice is at its top, LICENSE is the repository's text, taken from v1.0.13 because v1.0.9
  has no LICENSE file) sha256 24590c2e0e7e7210e7bda2e2c9d60f2fac72952f62b06c43fe1f8d4de4fdc29e
- deps/miniz/miniz.c, miniz.h (MIT, LICENSE.miniz) sha256 44d54a3caedf3eae0adc6b6e5a5024c5ba6543abc81d20e741d0353b801e57d3, 295d1a0041aea09609598c0f1f35c1977ca05ad662acbadcfdaac44c140af37b
Used by app/setup/skyprep/skyprep_main.cpp (dw5xl_skyprep) only. FFmpeg's EXR decoder could not read the owner's
PIZ-compressed float photos ("strange codes is not implemented").
