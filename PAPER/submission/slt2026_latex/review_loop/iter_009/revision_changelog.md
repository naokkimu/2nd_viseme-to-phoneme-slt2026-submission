# iter_009 revision changelog

- Ran deployment profiler (stored KenLM/RRF, cached full-pool RRF+KenLM, uncached 40-utt API timing)
- Ran live pub500 pipeline (beam + RRF+KenLM end-to-end; uncached subset)
- Ran map generalization (4 maps × 4 systems)
- Updated macros, setup deploy table, results (live + map_gen), ablations cross-ref, limitations
- Evidence copied to supplement/evidence/
