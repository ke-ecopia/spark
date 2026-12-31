import { expect, test, vi } from "vitest";
import { PagedSplats, SplatPager } from "../../src/SplatPager";

test("without AbortSignal.any, either signal cancels a page and both listeners are released", async () => {
  vi.stubGlobal("AbortSignal", {});
  try {
    for (const cancel of ["owner", "request", "already", "success"]) {
      const owner = new AbortController();
      const request = new AbortController();
      const removeOwner = vi.spyOn(owner.signal, "removeEventListener");
      const removeRequest = vi.spyOn(request.signal, "removeEventListener");
      const fetchWithSignal = vi.fn((_chunk: number, signal: AbortSignal) =>
        cancel === "success" ? Promise.resolve(42) : new Promise((_, reject) => {
          signal.addEventListener("abort", () => reject(signal.reason));
        }));
      const splats = Object.assign(Object.create(PagedSplats.prototype), {
        abortController: owner, fetchWithSignal,
      });
      if (cancel === "already") request.abort(cancel);
      const result = splats.fetchDecodeChunk(0, request.signal);
      if (cancel === "request") request.abort(cancel);
      if (cancel === "owner") owner.abort(cancel);
      if (cancel === "success") await expect(result).resolves.toBe(42);
      else await expect(result).rejects.toBe(cancel);
      if (cancel === "already") expect(fetchWithSignal).not.toHaveBeenCalled();
      else {
        expect(removeOwner).toHaveBeenCalledOnce();
        expect(removeRequest).toHaveBeenCalledOnce();
      }
    }
  } finally {
    vi.unstubAllGlobals();
  }
});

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

test("explicit page failure stops at three attempts and can be reset", async () => {
  vi.useFakeTimers();
  const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
  try {
    const pager = Object.create(SplatPager.prototype);
    const splats = { numSplats: 0, abortController: new AbortController(),
      fetchDecodeChunk: vi.fn().mockRejectedValue(new Error("503")) };
    Object.assign(pager, {
      maxPages: 1, numFetchers: 1, numDecodeAhead: 0, fetchers: [], fetched: [],
      pageFailures: new Map(), pageLru: new Set(), explicitDrawSignatures: new WeakMap(),
      splatsChunkToPage: new Map(), consumeLodTreeUpdates() {}, processUploads() {},
    });
    const drive = () => pager.setPageRequests([{ splats, chunk: 0 }]);
    for (let i = 0; i < 8; i++) {
      drive();
      await vi.advanceTimersByTimeAsync(1000);
    }
    expect(splats.fetchDecodeChunk).toHaveBeenCalledTimes(3);
    expect(drive()).toMatchObject({ failedPages: 1, uploadedPages: 0, requestedPages: 1 });
    pager.resetPageFailures();
    expect(drive().failedPages).toBe(0);
    expect(splats.fetchDecodeChunk).toHaveBeenCalledTimes(4);
    await vi.advanceTimersByTimeAsync(1000);
    pager.setPageRequests([]);
    expect(pager.pageFailures.size).toBe(0);
  } finally {
    warn.mockRestore();
    vi.useRealTimers();
  }
});

test("obsolete explicit requests do not allocate pages", () => {
  const pager = Object.create(SplatPager.prototype);
  const current = { numSplats: 0 };
  Object.assign(pager, {
    maxPages: 1, fetched: [{ splats: {}, chunk: 0, data: {} }],
    explicitDrawSignatures: new WeakMap(), splatsChunkToPage: new Map(), pageFailures: new Map(),
    driveFetchers() {}, consumeLodTreeUpdates() {}, processUploads() {},
    allocatePage() { throw new Error("obsolete request allocated a page"); },
  });
  const status = pager.setPageRequests([{ splats: current, chunk: 0 }]);
  expect(status.requestedPages).toBe(1);
  expect(pager.fetched).toHaveLength(0);
});
