import { afterEach, describe, expect, test, vi } from "vitest";
import { PackedSplats } from "../../src/PackedSplats";
import { SplatLoader } from "../../src/SplatLoader";
import { type SplatWorker, workerPool } from "../../src/SplatWorker";

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

async function mockDecoder() {
  const call = vi.fn(
    async (_name: string, args: { fileBytes?: Uint8Array }) => {
      structuredClone(args, {
        transfer: args.fileBytes ? [args.fileBytes.buffer] : [],
      });
      return {};
    },
  );
  vi.spyOn(workerPool, "withWorker").mockImplementation(async (callback) => {
    await Promise.resolve();
    return callback({ call } as unknown as SplatWorker);
  });
  const splats = new PackedSplats();
  await splats.initialized;
  vi.spyOn(splats, "initialize").mockImplementation(() => {});
  return { call, splats, loader: new SplatLoader() };
}

describe("SplatLoader worker byte input", () => {
  test.each([
    ["ArrayBuffer", new Uint8Array([1, 2, 3]).buffer],
    ["Uint8Array", new Uint8Array([1, 2, 3])],
    ["subarray", new Uint8Array([9, 1, 2, 3, 9]).subarray(1, 4)],
  ] as const)(
    "normalizes and copies %s before transfer",
    async (_name, input) => {
      const { call, splats, loader } = await mockDecoder();
      let transferred: Uint8Array | undefined;
      call.mockImplementationOnce(async (_name, args) => {
        expect(args.fileBytes).toBeInstanceOf(Uint8Array);
        expect(args.fileBytes?.byteOffset).toBe(0);
        expect(args.fileBytes?.buffer.byteLength).toBe(3);
        transferred = structuredClone(args, {
          transfer: args.fileBytes ? [args.fileBytes.buffer] : [],
        }).fileBytes;
        return {};
      });

      const result = await loader.loadInternalAsync({
        packedSplats: splats,
        fileBytes: input,
      });

      expect(result).toBe(splats);
      expect(call).toHaveBeenCalledExactlyOnceWith(
        "loadPackedSplats",
        expect.objectContaining({ url: undefined }),
        expect.any(Object),
      );
      expect(transferred).toEqual(new Uint8Array([1, 2, 3]));
      expect(new Uint8Array(input)).toEqual(new Uint8Array([1, 2, 3]));
    },
  );

  test("keeps URL loading without in-memory bytes", async () => {
    const { call, splats, loader } = await mockDecoder();
    vi.stubGlobal("window", { location: { href: "https://assets.invalid/" } });

    await loader.loadInternalAsync({
      packedSplats: splats,
      url: "scene.spz",
    });

    expect(call).toHaveBeenCalledExactlyOnceWith(
      "loadPackedSplats",
      expect.objectContaining({
        url: "https://assets.invalid/scene.spz",
        fileBytes: undefined,
      }),
      expect.any(Object),
    );
  });
});
