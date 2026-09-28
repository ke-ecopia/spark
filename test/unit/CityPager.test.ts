import { expect, test } from "vitest";
import { SplatPager } from "../../src/SplatPager";

test("explicit page uploads retain readiness and profiling after upstream upload refactor", () => {
  const pager = Object.create(SplatPager.prototype);
  const residency = { page: 0, numSplats: 0, uploaded: false };
  const shArrays = [new Uint32Array(4)];
  const events: unknown[] = [];
  let submitted: unknown;
  Object.assign(pager, {
    readyUploads: [{ page: 0, numSplats: 2, packedArray: new Uint32Array(8), shArrays }],
    pageToSplatsChunk: [{ splats: { rootUrl: "test.rad" }, chunk: 3 }],
    getSplatsChunk: () => residency,
    uploadPage: (_page: number, _packed: Uint32Array, sh: unknown) => { submitted = sh; },
    onLoadProfile: (event: unknown) => events.push(event),
  });
  pager.processUploads();
  expect(submitted).toBe(shArrays);
  expect(residency.uploaded).toBe(true);
  expect(residency.numSplats).toBe(2);
  expect(events).toHaveLength(1);
});

test("obsolete explicit requests do not allocate pages", () => {
  const pager = Object.create(SplatPager.prototype);
  const current = { numSplats: 0 };
  Object.assign(pager, {
    maxPages: 1, fetched: [{ splats: {}, chunk: 0, data: {} }],
    explicitDrawSignatures: new WeakMap(), splatsChunkToPage: new Map(),
    driveFetchers() {}, consumeLodTreeUpdates() {}, processUploads() {},
    allocatePage() { throw new Error("obsolete request allocated a page"); },
  });
  const status = pager.setPageRequests([{ splats: current, chunk: 0 }]);
  expect(status.requestedPages).toBe(1);
  expect(pager.fetched).toHaveLength(0);
});
