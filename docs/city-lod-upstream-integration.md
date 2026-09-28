# City LOD upstream integration (2026-09-28)

## Revisions and policy

- Custom baseline: `770b40a` on `feature/city-lod-export` (pushed before integration).
- Official Spark main: `9672638` (Spark 2.2.0).
- Fork `main` follows official main; city extensions remain on the feature branch.
- Integration was tested in a separate worktree before advancing the feature branch.

## Compatibility changes

Keep flat RAD page decoding, explicit CityLodScheduler page requests, stale-request
rejection, upload readiness and profiling. Adapt these extensions to upstream's
typed worker calls, consolidated WASM module, SH upload arrays and SH clamping API.
Keep the prebuilt package preparation hook. Rebuild WASM and all distribution
artifacts from the merged sources. Add explicit-page upload/stale-request tests.

The browser harness declares an empty favicon to avoid an unrelated favicon 404
failing its strict console-error assertion.

## Validation

- Rust workspace: 41 tests passed (7 build-lod, 34 spark-lib).
- Spark unit suite: 65 tests passed; TypeScript checks and production build passed.
- Upstream browser suite: all 13 rendering, LoD and paging tests passed.
- gs-viewer main `5877dc2`: 61 tests passed; production build passed.
- Browser smoke: OmniRooms 2DGS 200k and Project 1 mixed 0.125m release, no
  JavaScript or HTTP failures on either baseline or integration build.
- Project 1 fixed route: overview, near view, pan, return to overview. Both builds
  produced the same settled rendered counts (42, 11, 11, 42), requested page
  counts (43, 31, 30, 43), resident splat counts and stable stationary samples.
- Browser route results: `/tmp/spark-integration-route.json` (temporary local artifact).

Build environment: isolated Docker container, Node 22.13.1, Rust 1.96.1,
wasm-pack 0.15.0. Browser tests use locally installed Chromium because current
Playwright browser installation does not support the host's older Ubuntu release.

## Remaining cautions

This is targeted compatibility validation, not exhaustive testing of every scene,
SH degree or device. Dependency audit reports inherited fflate and picomatch
advisories; dependency remediation is separate from this upstream integration.
No training jobs or release assets were changed.

For rollback, pin the framework's Spark submodule to `770b40a` and rebuild the
viewer from its prebuilt distribution. Do not force-reset the published feature
branch or move custom changes onto the upstream-tracking main branch.
