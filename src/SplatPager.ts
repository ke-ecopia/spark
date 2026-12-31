import * as THREE from "three";

import { decode_rad_header } from "spark-rs";
import { evaluateExtSH } from "./ExtSplats";
import { evaluatePackedSH } from "./PackedSplats";
import { getSplatFileType, getSplatFileTypeFromPath } from "./SplatLoader";
import type { SplatSource } from "./SplatMesh";
import { workerPool } from "./SplatWorker";
import {
  DEFAULT_SPLAT_ENCODING,
  type ExtResult,
  LN_SCALE_MAX,
  LN_SCALE_MIN,
  type PackedResult,
  type RadMeta,
  type SplatEncoding,
  SplatFileType,
} from "./defines";
import * as dyno from "./dyno";
import { type DynoUsampler2DArray, pagedSplatTexCoord } from "./dyno";
import {
  decodeExtSplat,
  getTextureSize,
  removeWhere,
  unpackSplat,
  uploadU32DataTextureRows,
} from "./utils";
import * as wasm from "./wasm";

export interface PagedSplatsOptions {
  pager?: SplatPager;
  rootUrl?: string;
  requestHeader?: Record<string, string>;
  withCredentials?: boolean;
  fileBytes?: Uint8Array;
  fileType?: SplatFileType;
  maxSh?: number;
}

const PAGE_WIDTH = 256;
const PAGE_HEIGHT = 256;
const PAGE_SPLATS = PAGE_WIDTH * PAGE_HEIGHT; // 65536

function checkAborted(signal: AbortSignal) {
  if (signal.aborted) {
    throw signal.reason ?? new DOMException("Aborted", "AbortError");
  }
}

export class PagedSplats implements SplatSource {
  pager?: SplatPager;
  rootUrl: string;
  requestHeader?: Record<string, string>;
  withCredentials?: boolean;
  fileBytes?: Uint8Array;
  fileType?: SplatFileType;

  numSh: number;
  maxSh: number;
  sh1Codes?: Uint32Array;
  sh2Codes?: Uint32Array;
  sh3Codes?: Uint32Array | [Uint32Array, Uint32Array];

  numSplats: number;
  splatEncoding?: SplatEncoding;
  radMetaPromise?: Promise<{ meta: RadMeta; chunksStart: number }>;

  dynoNumSplats: dyno.DynoInt<"numSplats">;
  dynoIndices: dyno.DynoUsampler2D<"indices", THREE.DataTexture>;
  rgbMinMaxLnScaleMinMax: dyno.DynoVec4<
    THREE.Vector4,
    "rgbMinMaxLnScaleMinMax"
  >;
  lodOpacity: dyno.DynoBool<"lodOpacity">;
  dynoNumSh: dyno.DynoInt<"numSh">;
  shMax: dyno.DynoVec3<THREE.Vector3, "shMax">;

  readonly abortController: AbortController = new AbortController();

  constructor(options: PagedSplatsOptions) {
    this.pager = options.pager;
    this.rootUrl = options.rootUrl ?? "";
    this.requestHeader = options.requestHeader;
    this.withCredentials = options.withCredentials;
    this.numSh = 0;
    this.maxSh = options.maxSh ?? 3;

    this.numSplats = 0;

    this.dynoNumSplats = new dyno.DynoInt({ value: 0 });
    this.dynoIndices = new dyno.DynoUsampler2D({
      value: SplatPager.emptyIndicesTexture,
    });

    this.rgbMinMaxLnScaleMinMax = new dyno.DynoVec4({
      value: new THREE.Vector4(0.0, 1.0, LN_SCALE_MIN, LN_SCALE_MAX),
    });
    this.lodOpacity = new dyno.DynoBool({
      value: false,
    });

    this.dynoNumSh = new dyno.DynoInt({ value: 0 });
    this.shMax = new dyno.DynoVec3({ value: new THREE.Vector3() });

    this.fileBytes = options.fileBytes;
    this.fileType = options.fileType;
    if (!this.fileType && this.fileBytes) {
      this.fileType = getSplatFileType(this.fileBytes);
    }
    if (!this.fileType && this.rootUrl) {
      this.fileType = getSplatFileTypeFromPath(this.rootUrl);
    }
    if (!this.fileType) {
      throw new Error("Unable to determine file type");
    }
    if (this.fileType === SplatFileType.RAD) {
      this.radMetaPromise = this.getRadMeta();
    }
  }

  dispose() {
    if (this.dynoIndices.value !== SplatPager.emptyIndicesTexture) {
      this.dynoIndices.value.dispose();
      this.dynoIndices.value = SplatPager.emptyIndicesTexture;
    }

    this.abortController.abort();
  }

  setMaxSh(maxSh: number) {
    this.maxSh = maxSh;
  }

  getRadMeta(): Promise<{ meta: RadMeta; chunksStart: number }> {
    if (this.radMetaPromise) {
      return this.radMetaPromise;
    }

    this.radMetaPromise = (async () => {
      await wasm.initialization;

      if (this.fileBytes) {
        // Shouldn't be more than 1 MB, so don't send more data than that.
        const metaStart = decode_rad_header(this.fileBytes.slice(0, 1048576));
        if (metaStart) {
          return metaStart;
        }
        throw new Error("Failed to decode RAD header");
      }
      if (!this.rootUrl) {
        throw new Error("No url or fileBytes provided");
      }

      // We don't know how big the header will be. Most likely 64KB will be enough,
      // but try larger blocks in backoff if it wasn't enough.
      for (const tryBytes of [65536, 256 * 1024, 1024 * 1024]) {
        const bytes = await fetchRange({
          url: this.rootUrl,
          requestHeader: this.requestHeader,
          withCredentials: this.withCredentials,
          offset: 0,
          bytes: tryBytes,
        });
        const metaStart = decode_rad_header(bytes);
        if (metaStart) {
          return metaStart;
        }
      }
      throw new Error("Failed to decode RAD header");
    })().then((metaStart) => {
      // console.log("RAD meta: ", metaStart.meta);
      return metaStart;
    });

    this.radMetaPromise.catch((error) => {
      console.error(error);
      // Allow it to be tried again
      // this.radMetaPromise = undefined;
    });

    return this.radMetaPromise;
  }

  chunkUrl(chunk: number): string {
    return this.rootUrl.replace(/-lod-0\./, `-lod-${chunk}.`);
  }

  async fetchDecodeChunk(chunk: number, requestSignal?: AbortSignal, onDownloaded?: () => void) {
    const owner = this.abortController.signal;
    if (!requestSignal || typeof AbortSignal.any === "function") {
      const signal = requestSignal ? AbortSignal.any([owner, requestSignal]) : owner;
      return this.fetchWithSignal(chunk, signal, onDownloaded);
    }

    // Older Safari lacks AbortSignal.any. Don't retain a listener per completed page.
    checkAborted(owner);
    checkAborted(requestSignal);
    const combined = new AbortController();
    const stopOwner = () => combined.abort(owner.reason);
    const stopRequest = () => combined.abort(requestSignal.reason);
    owner.addEventListener("abort", stopOwner);
    requestSignal.addEventListener("abort", stopRequest);
    try {
      return await this.fetchWithSignal(chunk, combined.signal, onDownloaded);
    } finally {
      owner.removeEventListener("abort", stopOwner);
      requestSignal.removeEventListener("abort", stopRequest);
    }
  }

  private async fetchWithSignal(chunk: number, signal: AbortSignal, onDownloaded?: () => void) {
    checkAborted(signal);
    let decodeBytes = undefined;
    const profile = this.pager?.onLoadProfile;
    let fetchStart = profile ? performance.now() : 0;
    const emit = (stage: string, start: number, bytes?: number) => {
      profile?.({ stage, start, duration: performance.now() - start,
        url: this.rootUrl ?? "", chunk, bytes });
    };

    if (this.fileType === SplatFileType.RAD) {
      // Overlap one decoder's WASM startup with the first RAD download.
      if (!workerPool.numWorkers && workerPool.maxWorkers > 0) {
        void workerPool.withWorker(async () => {}).catch(() => {
          // The actual decode will retry and report worker creation failures.
        });
      }
      if (profile) {
        await wasm.initialization;
        emit("wasm_init_wait", fetchStart);
        fetchStart = performance.now();
      }
      const { meta, chunksStart } = await this.getRadMeta();
      // RAD metadata is shared by all pages; cancel only this page's work.
      checkAborted(signal);
      if (profile) { emit("metadata_wait", fetchStart); fetchStart = performance.now(); }
      if (chunk < 0 || chunk >= meta.chunks.length) {
        throw new Error(
          `Chunk index out of range: ${chunk} (max: ${meta.chunks.length - 1})`,
        );
      }
      let { offset, bytes, filename } = meta.chunks[chunk];

      if (filename) {
        if (this.fileBytes) {
          throw new Error("Chunked RAD file not supported with fileBytes");
        }
        const resolvedRoot = new URL(
          this.rootUrl,
          window.location.href,
        ).toString();
        const chunkUrl = new URL(filename, resolvedRoot).toString();
        decodeBytes = await fetchRange({
          url: chunkUrl,
          requestHeader: this.requestHeader,
          withCredentials: this.withCredentials,
          signal,
        });
      } else {
        offset += chunksStart;
        // console.log(`Fetching chunk ${chunk} at offset ${offset} with bytes ${bytes}`);
        if (this.fileBytes) {
          if (offset < 0 || offset + bytes > this.fileBytes.length) {
            throw new Error(
              `Invalid chunk offset or bytes: ${offset} + ${bytes} > ${this.fileBytes.length}`,
            );
          }
          decodeBytes = this.fileBytes.slice(offset, offset + bytes);
        } else if (this.rootUrl) {
          decodeBytes = await fetchRange({
            url: this.rootUrl,
            requestHeader: this.requestHeader,
            withCredentials: this.withCredentials,
            offset,
            bytes,
            signal,
          });
        } else {
          throw new Error("No url or fileBytes provided");
        }
      }
    } else if (this.fileBytes) {
      // Fall through
    } else if (this.rootUrl) {
      const url = this.chunkUrl(chunk);
      const request = new Request(url, {
        headers: this.requestHeader
          ? new Headers(this.requestHeader)
          : undefined,
        credentials: this.withCredentials ? "include" : "same-origin",
        signal,
      });
      const response = await fetch(request);
      if (!response.ok || !response.body) {
        throw new Error(
          `Failed to fetch "${url}": ${response.status} ${response.statusText}`,
        );
      }
      decodeBytes = new Uint8Array(await response.arrayBuffer());
    } else {
      throw new Error("No url or fileBytes provided");
    }

    checkAborted(signal);
    if (profile) { emit("fetch", fetchStart, decodeBytes?.byteLength); }
    onDownloaded?.();
    const queueStart = profile ? performance.now() : 0;
    let decodeStart = queueStart;
    const decoded = await workerPool.withWorker(async (worker) => {
      checkAborted(signal);
      if (profile) { emit("worker_queue", queueStart); decodeStart = performance.now(); }
      if (!this.pager) {
        throw new Error("PagedSplats.pager not set");
      }
      if (!this.pager.extSplats) {
        const result = await worker.call("loadPackedSplats", {
          fileBytes: decodeBytes,
          pathName: this.chunkUrl(chunk),
          sh1Codes: this.sh1Codes?.slice(),
          sh2Codes: this.sh2Codes?.slice(),
          sh3Codes: (this.sh3Codes as Uint32Array | undefined)?.slice(),
        });
        const lodSplats = "lodSplats" in result ? result.lodSplats : result;
        if (!this.splatEncoding) {
          this.splatEncoding = lodSplats.splatEncoding;

          this.numSh = lodSplats.extra.sh3
            ? 3
            : lodSplats.extra.sh2
              ? 2
              : lodSplats.extra.sh1
                ? 1
                : 0;

          this.rgbMinMaxLnScaleMinMax.value.set(
            this.splatEncoding.rgbMin,
            this.splatEncoding.rgbMax,
            this.splatEncoding.lnScaleMin,
            this.splatEncoding.lnScaleMax,
          );

          this.lodOpacity.value = this.splatEncoding.lodOpacity;

          this.shMax.value.set(
            this.splatEncoding.sh1Max,
            this.splatEncoding.sh2Max,
            this.splatEncoding.sh3Max,
          );
        }
        this.sh1Codes = lodSplats.extra.sh1Codes ?? this.sh1Codes;
        this.sh2Codes = lodSplats.extra.sh2Codes ?? this.sh2Codes;
        this.sh3Codes = lodSplats.extra.sh3Codes ?? this.sh3Codes;
        return lodSplats;
      }

      const sh3Codes = this.sh3Codes as [Uint32Array, Uint32Array] | undefined;
      const result = await worker.call("loadExtSplats", {
        fileBytes: decodeBytes,
        pathName: this.chunkUrl(chunk),
        sh1Codes: this.sh1Codes?.slice(),
        sh2Codes: this.sh2Codes?.slice(),
        sh3Codes: sh3Codes
          ? [sh3Codes[0].slice(), sh3Codes[1].slice()]
          : undefined,
      });
      const lodSplats = "lodSplats" in result ? result.lodSplats : result;
      if (!this.splatEncoding) {
        this.splatEncoding = DEFAULT_SPLAT_ENCODING;
        this.numSh =
          lodSplats.extra.sh3a && lodSplats.extra.sh3b
            ? 3
            : lodSplats.extra.sh2
              ? 2
              : lodSplats.extra.sh1
                ? 1
                : 0;
      }
      this.sh1Codes = lodSplats.extra.sh1Codes ?? this.sh1Codes;
      this.sh2Codes = lodSplats.extra.sh2Codes ?? this.sh2Codes;
      this.sh3Codes = lodSplats.extra.sh3Codes ?? this.sh3Codes;
      return lodSplats;
    });
    if (profile) { emit("decode_pack_rpc", decodeStart); }
    checkAborted(signal);
    return decoded;
  }

  /** Draw nothing until the next update(), keeping the indices texture allocated. */
  clear() {
    this.numSplats = 0;
    this.dynoNumSplats.value = 0;
  }

  update(numSplats: number, indices: Uint32Array) {
    if (!this.pager) {
      throw new Error("PagedSplats.pager not set");
    }

    const renderer = this.pager.renderer;
    this.numSplats = numSplats;
    this.dynoNumSplats.value = this.numSplats;
    const rows = Math.ceil(numSplats / 16384);

    let indicesTexture =
      this.dynoIndices.value === SplatPager.emptyIndicesTexture
        ? undefined
        : this.dynoIndices.value;
    if (indicesTexture && rows > indicesTexture.image.height) {
      indicesTexture.dispose();
      indicesTexture = undefined;
    }

    if (!indicesTexture) {
      indicesTexture = new THREE.DataTexture(
        indices,
        4096,
        rows,
        THREE.RGBAIntegerFormat,
        THREE.UnsignedIntType,
      );
      indicesTexture.internalFormat = "RGBA32UI";
      indicesTexture.needsUpdate = true;
      renderer.initTexture(indicesTexture);
      this.dynoIndices.value = indicesTexture;
    } else {
      const textureIndices = indicesTexture.image.data as Uint32Array;
      textureIndices.set(indices.subarray(0, numSplats));

      uploadU32DataTextureRows(
        renderer,
        indicesTexture,
        4096,
        rows,
        textureIndices,
      );
    }
  }

  prepareFetchSplat() {}

  getNumSplats(): number {
    return this.numSplats;
  }

  hasRgbDir(): boolean {
    if (!this.pager) {
      return false;
    }
    return Math.min(this.numSh, this.maxSh, this.pager.maxSh) > 0;
  }

  getNumSh(): number {
    return this.numSh;
  }

  fetchSplat({
    index,
    viewOrigin,
  }: {
    index: dyno.DynoVal<"int">;
    viewOrigin?: dyno.DynoVal<"vec3">;
  }): dyno.DynoVal<typeof dyno.Gsplat> {
    if (!this.pager) {
      throw new Error("PagedSplats.pager not set");
    }

    const splatIndex = this.pager.readIndex.apply({
      index,
      numSplats: this.dynoNumSplats,
      indices: this.dynoIndices,
    }).index;

    if (!this.pager.extSplats) {
      if (this.hasRgbDir() && viewOrigin) {
        this.dynoNumSh.value = Math.min(
          this.numSh,
          this.maxSh,
          this.pager.maxSh,
        );
        return this.pager.readSplatDir.apply({
          index: splatIndex,
          rgbMinMaxLnScaleMinMax: this.rgbMinMaxLnScaleMinMax,
          lodOpacity: this.lodOpacity,
          viewOrigin,
          numSh: this.dynoNumSh,
          shMax: this.shMax,
        }).gsplat;
      }
      return this.pager.readSplat.apply({
        index: splatIndex,
        rgbMinMaxLnScaleMinMax: this.rgbMinMaxLnScaleMinMax,
        lodOpacity: this.lodOpacity,
      }).gsplat;
    }

    if (this.hasRgbDir() && viewOrigin) {
      this.dynoNumSh.value = Math.min(this.numSh, this.maxSh, this.pager.maxSh);
      return this.pager.readSplatExtDir.apply({
        index: splatIndex,
        viewOrigin,
        numSh: this.dynoNumSh,
      }).gsplat;
    }
    return this.pager.readSplatExt.apply({ index: splatIndex }).gsplat;
  }

  // Iterate over Gsplats index 0..=(this.numSplats-1), unpack each Gsplat
  // and invoke the callback function with the Gsplat attributes.
  forEachSplat(
    callback: (
      index: number,
      center: THREE.Vector3,
      scales: THREE.Vector3,
      quaternion: THREE.Quaternion,
      opacity: number,
      color: THREE.Color,
    ) => void,
  ) {
    if (!this.pager || !this.numSplats) {
      return;
    }
    const extSplats = this.pager.extSplats;
    const indices = this.dynoIndices.value.image.data as Uint32Array;
    const packedSplatArray = this.pager.packedTexture.value.image
      .data as Uint32Array;
    const extPackedSplatArray = this.pager.extTexture.value.image
      .data as Uint32Array;
    const extArrays: [Uint32Array, Uint32Array] = [
      packedSplatArray,
      extPackedSplatArray,
    ];

    for (let i = 0; i < this.numSplats; ++i) {
      const splatIndex = indices[i];
      const unpacked = extSplats
        ? decodeExtSplat(extArrays, splatIndex)
        : unpackSplat(packedSplatArray, splatIndex, this.splatEncoding);
      callback(
        i,
        unpacked.center,
        unpacked.scales,
        unpacked.quaternion,
        unpacked.opacity,
        unpacked.color,
      );
    }
  }
}

export interface SplatPagerOptions {
  /**
   * THREE.WebGLRenderer instance to upload texture data
   */
  renderer: THREE.WebGLRenderer;
  /**
   * Whether to use extended Gsplat encoding for paged splats.
   * @default false
   */
  extSplats?: boolean;
  /**
   * Maximum size of splat page pool
   * @default 65536 * 256 = 16777216
   */
  maxSplats?: number;
  /**
   * Maximum number of spherical harmonics to keep
   * @default 3
   */
  maxSh?: number;
  /**
   * Automatically drive page fetching, or poll via drive()
   * @default true
   */
  autoDrive?: boolean;
  /** Grace period for transiently obsolete explicit page requests (milliseconds). */
  staleFetchGraceMs?: number;
  /**
   * Number of parallel chunk fetchers
   * @default 3
   */
  numFetchers?: number;
  /** Additional in-flight decode jobs permitted beyond the download slots. Default 0. */
  numDecodeAhead?: number;
  /**
   * Called after each chunk fetch attempt settles (success or failure);
   * a render is needed to page in the chunk or retry.
   */
  onUpdate: () => void;
}

interface PageUpload {
  page: number;
  numSplats: number;
  packedArray: Uint32Array;
  extArray?: Uint32Array;
  shArrays: Array<Uint32Array>;
}

export interface SplatPageRequest {
  splats: PagedSplats;
  chunk: number;
  /** Prefer caching displayed coverage over speculative pages; never pins a page. */
  retainInCache?: boolean;
}

export interface SplatPageRequestStatus {
  requestedPages: number;
  failedPages?: number;
  residentPages: number;
  uploadedPages: number;
  residentSplats: number;
}

type SplatPageResidency = {
  page: number;
  lru: number;
  numSplats: number;
  uploaded: boolean;
  presented?: boolean;
};

export class SplatPager {
  readonly renderer: THREE.WebGLRenderer;

  readonly extSplats: boolean;
  readonly maxPages: number;
  readonly maxSplats: number;
  readonly pageSplats: number;

  readonly maxSh: number;
  curSh: number;

  autoDrive: boolean;
  numFetchers: number;
  numDecodeAhead: number;
  onUpdate?: () => void;
  fetchPause = 0;
  staleFetchGraceMs: number;
  onLoadProfile?: (event: { stage: string; start: number; duration: number;
    url: string; chunk: number; bytes?: number }) => void;

  splatsChunkToPage: Map<PagedSplats, (SplatPageResidency | undefined)[]> =
    new Map();
  pageToSplatsChunk: (
    | { splats: PagedSplats; chunk: number; time: number }
    | undefined
  )[] = [];
  private readonly pageFreelist: number[];
  private readonly pageLru: Set<{ page: number; lru: number; presented?: boolean }>;
  private freeablePages: number[];
  private newUploads: PageUpload[];
  private readonly readyUploads: PageUpload[];
  lodTreeUpdates: {
    splats: PagedSplats;
    page: number;
    chunk: number;
    numSplats: number;
    lodTree?: Uint32Array;
  }[];

  private readonly fetchers: {
    splats: PagedSplats; chunk: number; controller: AbortController; obsoleteAt?: number; decoding?: boolean;
  }[];
  private readonly fetched: {
    splats: PagedSplats;
    chunk: number;
    data: PackedResult | ExtResult;
  }[];
  fetchPriority: SplatPageRequest[];
  private explicitRequests?: Map<PagedSplats, Set<number>>;
  private pageFailures = new Map<PagedSplats, Map<number, number>>();

  resetPageFailures() {
    this.pageFailures.clear();
  }

  pageFailed(splats: PagedSplats, chunk: number) {
    return (this.pageFailures.get(splats)?.get(chunk) ?? 0) >= 3;
  }
  private explicitDrawSignatures = new WeakMap<PagedSplats, string>();

  packedTexture: dyno.DynoUsampler2DArray<
    "packedTexture",
    THREE.DataArrayTexture
  >;
  extTexture: dyno.DynoUsampler2DArray<"extTexture", THREE.DataArrayTexture>;
  readonly shTextures: [
    dyno.DynoUsampler2DArray<"sh1", THREE.DataArrayTexture>,
    dyno.DynoUsampler2DArray<"sh2", THREE.DataArrayTexture>,
    dyno.DynoUsampler2DArray<"sh3", THREE.DataArrayTexture>,
    dyno.DynoUsampler2DArray<"sh3b", THREE.DataArrayTexture>,
  ];

  readIndex: dyno.DynoBlock<
    { index: "int"; numSplats: "int"; indices: "usampler2D" },
    { index: "int" }
  >;
  readSplat: dyno.DynoBlock<
    { index: "int"; rgbMinMaxLnScaleMinMax: "vec4"; lodOpacity: "bool" },
    { gsplat: typeof dyno.Gsplat }
  >;
  readSplatExt: dyno.DynoBlock<
    { index: "int" },
    { gsplat: typeof dyno.Gsplat }
  >;
  readSplatDir: dyno.DynoBlock<
    {
      index: "int";
      rgbMinMaxLnScaleMinMax: "vec4";
      lodOpacity: "bool";
      viewOrigin: "vec3";
      numSh: "int";
      shMax: "vec3";
    },
    { gsplat: typeof dyno.Gsplat }
  >;
  readSplatExtDir: dyno.DynoBlock<
    { index: "int"; viewOrigin: "vec3"; numSh: "int" },
    { gsplat: typeof dyno.Gsplat }
  >;

  constructor(options: SplatPagerOptions) {
    this.renderer = options.renderer;
    this.extSplats = options.extSplats ?? false;

    this.pageSplats = PAGE_SPLATS;
    this.maxSplats = options.maxSplats ?? 16777216;
    this.maxPages = Math.ceil(this.maxSplats / PAGE_SPLATS);
    this.maxSplats = this.maxPages * PAGE_SPLATS;

    this.maxSh = options.maxSh ?? 3;
    this.curSh = 0;

    this.autoDrive = options.autoDrive ?? true;
    this.staleFetchGraceMs = Math.max(0, options.staleFetchGraceMs ?? 200);
    this.numFetchers = options.numFetchers ?? 3;
    this.numDecodeAhead = Number.isFinite(options.numDecodeAhead)
      ? Math.max(0, Math.floor(options.numDecodeAhead!)) : 0;
    this.onUpdate = options.onUpdate;

    this.splatsChunkToPage = new Map();
    this.pageToSplatsChunk = new Array(this.maxPages);
    this.pageFreelist = Array.from({ length: this.maxPages }, (_, i) => i);
    this.pageLru = new Set();
    this.freeablePages = [];
    this.newUploads = [];
    this.readyUploads = [];
    this.lodTreeUpdates = [];

    this.fetchers = [];
    this.fetched = [];
    this.fetchPriority = [];

    this.packedTexture = new dyno.DynoUsampler2DArray({
      value: this.newUint32ArrayTexture(4),
    });
    this.extTexture = new dyno.DynoUsampler2DArray({
      value: this.extSplats
        ? this.newUint32ArrayTexture(4)
        : SplatPager.emptyExtTexture,
    });

    const emptyShTextures = this.extSplats
      ? SplatPager.emptyExtShTextures
      : SplatPager.emptyShTextures;
    this.shTextures = emptyShTextures.map(
      (texture) =>
        new dyno.DynoUsampler2DArray({
          value: texture,
        }),
    ) as typeof this.shTextures;

    this.readIndex = dyno.dynoBlock(
      { index: "int", numSplats: "int", indices: "usampler2D" },
      { index: "int" },
      ({ index, numSplats, indices }) => {
        return new dyno.Dyno({
          inTypes: {
            index: "int",
            numSplats: "int",
            indices: "usampler2D",
          },
          outTypes: { index: "int" },
          inputs: {
            index,
            numSplats,
            indices,
          },
          statements: ({ inputs, outputs }) =>
            dyno.unindentLines(/* glsl */ `
            if (${inputs.index} >= ${inputs.numSplats}) {
              return;
            }

            ivec2 indexCoord = ivec2((${inputs.index} >> 2) & 4095, ${inputs.index} >> 14);
            uint index = texelFetch(${inputs.indices}, indexCoord, 0)[${inputs.index} & 3];
            ${outputs.index} = int(index);
          `),
        }).outputs;
      },
    );

    this.readSplat = dyno.dynoBlock(
      { index: "int", rgbMinMaxLnScaleMinMax: "vec4", lodOpacity: "bool" },
      { gsplat: dyno.Gsplat },
      ({ index, rgbMinMaxLnScaleMinMax, lodOpacity }) => {
        return new dyno.Dyno({
          inTypes: {
            index: "int",
            packedTexture: "usampler2DArray",
            rgbMinMaxLnScaleMinMax: "vec4",
            lodOpacity: "bool",
          },
          outTypes: { gsplat: dyno.Gsplat },
          inputs: {
            index,
            packedTexture: this.packedTexture,
            rgbMinMaxLnScaleMinMax,
            lodOpacity,
          },
          globals: () => [dyno.defineGsplat],
          statements: ({ inputs, outputs }) =>
            dyno.unindentLines(/* glsl */ `
            int index = ${inputs.index};
            ivec3 splatCoord = pagedSplatTexCoord(index);
            uvec4 packedData = texelFetch(${inputs.packedTexture}, splatCoord, 0);

            unpackSplatEncoding(packedData, ${outputs.gsplat}.center, ${outputs.gsplat}.scales, ${outputs.gsplat}.quaternion, ${outputs.gsplat}.rgba, ${inputs.rgbMinMaxLnScaleMinMax});
            if ((${outputs.gsplat}.rgba.a == 0.0) || all(equal(${outputs.gsplat}.scales, vec3(0.0, 0.0, 0.0)))) {
              return;
            }
            
            ${outputs.gsplat}.index = index;
            ${outputs.gsplat}.flags = GSPLAT_FLAG_ACTIVE;
            if (${inputs.lodOpacity}) {
              ${outputs.gsplat}.rgba.a *= 2.0;
            }
          `),
        }).outputs;
      },
    );

    this.readSplatDir = dyno.dynoBlock(
      {
        index: "int",
        rgbMinMaxLnScaleMinMax: "vec4",
        lodOpacity: "bool",
        viewOrigin: "vec3",
        numSh: "int",
        shMax: "vec3",
      },
      { gsplat: dyno.Gsplat },
      ({
        index,
        rgbMinMaxLnScaleMinMax,
        lodOpacity,
        viewOrigin,
        numSh,
        shMax,
      }) => {
        if (
          !index ||
          !rgbMinMaxLnScaleMinMax ||
          !lodOpacity ||
          !viewOrigin ||
          !numSh ||
          !shMax
        ) {
          throw new Error("index and viewOrigin are required");
        }
        let gsplat = this.readSplat.apply({
          index,
          rgbMinMaxLnScaleMinMax,
          lodOpacity,
        }).gsplat;

        const splatCenter = dyno.splitGsplat(gsplat).outputs.center;
        const viewDir = dyno.normalize(dyno.sub(splatCenter, viewOrigin));
        let rgb = evaluatePackedSH({
          coord: pagedSplatTexCoord(index),
          viewDir,
          numSh,
          sh1Texture: this.shTextures[0],
          sh2Texture: this.shTextures[1],
          sh3Texture: this.shTextures[2],
          shMax,
        }).rgb;
        rgb = dyno.add(rgb, dyno.splitGsplat(gsplat).outputs.rgb);
        gsplat = dyno.combineGsplat({ gsplat, rgb });
        return { gsplat };
      },
    );

    this.readSplatExt = dyno.dynoBlock(
      { index: "int" },
      { gsplat: dyno.Gsplat },
      ({ index }) => {
        return new dyno.Dyno({
          inTypes: {
            index: "int",
            extTexture1: "usampler2DArray",
            extTexture2: "usampler2DArray",
          },
          outTypes: { gsplat: dyno.Gsplat },
          inputs: {
            index,
            extTexture1: this.packedTexture,
            extTexture2: this.extTexture,
          },
          globals: () => [dyno.defineGsplat],
          statements: ({ inputs, outputs }) =>
            dyno.unindentLines(/* glsl */ `
            int index = ${inputs.index};
            ivec3 splatCoord = ivec3(index & 255, (index >> 8) & 255, index >> 16);
            uvec4 ext1 = texelFetch(${inputs.extTexture1}, splatCoord, 0);
            float alpha = unpackSplatExtAlpha(ext1);
            if (alpha == 0.0) {
              return;
            }

            uvec4 ext2 = texelFetch(${inputs.extTexture2}, splatCoord, 0);
            unpackSplatExt(ext1, ext2, ${outputs.gsplat}.center, ${outputs.gsplat}.scales, ${outputs.gsplat}.quaternion, ${outputs.gsplat}.rgba);
            if (all(equal(${outputs.gsplat}.scales, vec3(0.0, 0.0, 0.0)))) {
              return;
            }

            ${outputs.gsplat}.index = index;
            ${outputs.gsplat}.flags = GSPLAT_FLAG_ACTIVE;
          `),
        }).outputs;
      },
    );

    this.readSplatExtDir = dyno.dynoBlock(
      {
        index: "int",
        viewOrigin: "vec3",
        numSh: "int",
      },
      { gsplat: dyno.Gsplat },
      ({ index, viewOrigin, numSh }) => {
        if (!index || !viewOrigin || !numSh) {
          throw new Error("index and viewOrigin are required");
        }
        let gsplat = this.readSplatExt.apply({ index }).gsplat;

        const splatCenter = dyno.splitGsplat(gsplat).outputs.center;
        const viewDir = dyno.normalize(dyno.sub(splatCenter, viewOrigin));
        let rgb = evaluateExtSH({
          coord: pagedSplatTexCoord(index),
          viewDir,
          numSh,
          sh1Texture: this.shTextures[0],
          sh2Texture: this.shTextures[1],
          sh3TextureA: this.shTextures[2],
          sh3TextureB: this.shTextures[3],
        }).rgb;
        rgb = dyno.add(rgb, dyno.splitGsplat(gsplat).outputs.rgb);
        gsplat = dyno.combineGsplat({ gsplat, rgb });
        return { gsplat };
      },
    );
  }

  dispose() {
    this.autoDrive = false;
    this.numFetchers = 0;
    this.onUpdate = undefined;
    for (const fetcher of this.fetchers) fetcher.controller.abort();
    this.fetchers.length = 0;

    this.packedTexture.value.dispose();
    this.packedTexture.value.source.data = null;
    if (this.extTexture.value !== SplatPager.emptyExtTexture) {
      this.extTexture.value.dispose();
      this.extTexture.value.source.data = null;
    }

    const emptyShTextures = this.extSplats
      ? SplatPager.emptyExtShTextures
      : SplatPager.emptyShTextures;
    for (let i = 0; i < emptyShTextures.length; i++) {
      const texture = this.shTextures[i].value;
      if (texture !== emptyShTextures[i]) {
        texture.dispose();
        texture.source.data = null;
      }
    }
  }

  private ensureShTextures(numTextures: number) {
    const emptyShTextures = this.extSplats
      ? SplatPager.emptyExtShTextures
      : SplatPager.emptyShTextures;
    for (let i = 0; i < numTextures; i++) {
      if (this.shTextures[i].value === emptyShTextures[i]) {
        const elementsPerSplat =
          this.shTextures[i].value === SplatPager.emptyUint32x2 ? 2 : 4;
        this.shTextures[i].value = this.newUint32ArrayTexture(elementsPerSplat);
      }
    }
  }

  private allocatePage(): number | undefined {
    return this.pageFreelist.shift();
  }

  getSplatsChunk(splats: PagedSplats, chunk: number) {
    const chunks = this.splatsChunkToPage.get(splats);
    if (!chunks) {
      return undefined;
    }
    return chunks[chunk];
  }

  /**
   * Drive an explicit page working set without invoking Spark's logical-tree
   * traversal. Requests are ordered by priority and share this pager's GPU pool.
   */
  setPageRequests(requests: SplatPageRequest[]): SplatPageRequestStatus {
    const seen = new Map<PagedSplats, Set<number>>();
    const uniqueRequests: SplatPageRequest[] = [];
    for (const request of requests) {
      if (!Number.isInteger(request.chunk) || request.chunk < 0) {
        throw new Error(`Invalid splat page index: ${request.chunk}`);
      }
      let chunks = seen.get(request.splats);
      if (!chunks) {
        chunks = new Set();
        seen.set(request.splats, chunks);
      }
      if (!chunks.has(request.chunk)) {
        chunks.add(request.chunk);
        uniqueRequests.push(request);
      }
    }

    // Only the admitted priority window may allocate GPU pages. Late fetches
    // from an obsolete view must not evict this view's committed coverage.
    this.fetchPriority = uniqueRequests.slice(0, this.maxPages);
    // Retry exhausted pages only after leaving the view or refreshing credentials.
    for (const [splats, failures] of this.pageFailures) {
      for (const chunk of failures.keys()) {
        if (!seen.get(splats)?.has(chunk)) failures.delete(chunk);
      }
      if (!failures.size) this.pageFailures.delete(splats);
    }
    this.explicitRequests = new Map();
    for (const { splats, chunk, retainInCache } of this.fetchPriority) {
      const residency = this.getSplatsChunk(splats, chunk);
      if (retainInCache && residency?.uploaded) residency.presented = true;
      let chunks = this.explicitRequests.get(splats);
      if (!chunks) {
        chunks = new Set();
        this.explicitRequests.set(splats, chunks);
      }
      chunks.add(chunk);
    }
    this.driveFetchers();
    this.processFetched();

    // The internal LOD renderer normally advances these queues. External page
    // control has no LOD worker, so advance and upload them here instead.
    this.consumeLodTreeUpdates();
    this.processUploads();

    let residentPages = 0;
    let uploadedPages = 0;
    let failedPages = 0;
    let residentSplats = 0;
    for (const [splats, requestedChunks] of seen) {
      const residentChunks: SplatPageResidency[] = [];
      for (const chunk of requestedChunks) {
        if (this.pageFailed(splats, chunk)) failedPages++;
        const residency = this.getSplatsChunk(splats, chunk);
        if (residency) {
          residentPages += 1;
          if (residency.uploaded) {
            uploadedPages += 1;
            residentSplats += residency.numSplats;
            residentChunks.push(residency);
          }
        }
      }

      const numSplats = residentChunks.reduce(
        (sum, residency) => sum + residency.numSplats,
        0,
      );
      if (numSplats === 0) {
        if (splats.numSplats !== 0) {
          splats.update(0, new Uint32Array());
        }
        this.explicitDrawSignatures.delete(splats);
        continue;
      }

      const signature = residentChunks.map(({ page, numSplats }) => `${page}:${numSplats}`).join(",");
      if (splats.numSplats === numSplats && this.explicitDrawSignatures.get(splats) === signature) {
        continue;
      }

      const rows = Math.ceil(numSplats / 16384);
      const indices = new Uint32Array(rows * 16384);
      let offset = 0;
      for (const residency of residentChunks) {
        const pageBase = residency.page * PAGE_SPLATS;
        for (let index = 0; index < residency.numSplats; index += 1) {
          indices[offset++] = pageBase + index;
        }
      }
      splats.update(numSplats, indices);
      this.explicitDrawSignatures.set(splats, signature);
    }

    // A source that was selected on the previous call but is no longer in the
    // working set must stop drawing immediately, even if its pages remain cached.
    for (const splats of this.splatsChunkToPage.keys()) {
      if (!seen.has(splats) && splats.numSplats !== 0) {
        splats.update(0, new Uint32Array());
        this.explicitDrawSignatures.delete(splats);
      }
    }

    return {
      requestedPages: uniqueRequests.length,
      failedPages,
      residentPages,
      uploadedPages,
      residentSplats,
    };
  }

  private insertSplatsChunkPage(
    splats: PagedSplats,
    chunk: number,
    page: number,
    now: number,
  ) {
    if (!this.splatsChunkToPage.has(splats)) {
      this.splatsChunkToPage.set(splats, []);
    }
    const chunks = this.splatsChunkToPage.get(splats);
    if (!chunks) {
      throw new Error("impossible");
    }
    if (chunk >= chunks.length) {
      chunks.length = chunk + 1;
    }
    const pageLru = { page, lru: now, numSplats: 0, uploaded: false };
    chunks[chunk] = pageLru;
    this.pageLru.add(pageLru);

    this.pageToSplatsChunk[page] = { splats, chunk, time: performance.now() };
    return pageLru;
  }

  private removeSplatsChunkPage(
    splats: PagedSplats,
    chunk: number,
    page: number,
  ) {
    const chunks = this.splatsChunkToPage.get(splats);
    if (!chunks) {
      throw new Error("impossible");
    }

    const pageLru = chunks[chunk];
    if (!pageLru) {
      throw new Error(
        `pageLru not found for splats: ${splats}, chunk: ${chunk}, page: ${page}`,
      );
    }
    this.pageLru.delete(pageLru);

    chunks[chunk] = undefined;

    while (chunks.length > 0 && chunks[chunks.length - 1] === undefined) {
      chunks.pop();
    }
    if (chunks.length === 0) {
      this.splatsChunkToPage.delete(splats);
    }

    this.pageToSplatsChunk[page] = undefined;
    while (
      this.pageToSplatsChunk.length > 0 &&
      this.pageToSplatsChunk[this.pageToSplatsChunk.length - 1] === undefined
    ) {
      this.pageToSplatsChunk.pop();
    }
  }

  removeSplats(splats: PagedSplats) {
    this.pageFailures.delete(splats);
    const freedPages = new Set<number>();

    const chunks = this.splatsChunkToPage.get(splats);
    if (chunks) {
      while (chunks.length > 0) {
        const chunk = chunks.pop();
        if (chunk) {
          const { page } = chunk;
          this.pageToSplatsChunk[page] = undefined;
          freedPages.add(page);
          this.pageFreelist.push(page);
          this.pageLru.delete(chunk);
        }
      }
      this.splatsChunkToPage.delete(splats);
      this.freeablePages = this.freeablePages.filter(
        (page) => !freedPages.has(page),
      );
    }

    // Nothing queued may still refer to these splats or their freed pages:
    // a chunk that landed after the last consume would otherwise be inserted
    // into a future tree for the same splats, pointing at a page we no
    // longer own. This must run even when no pages are mapped yet: the root
    // chunk may be sitting in `fetched`, and processFetched would map it for
    // splats that no longer have a tree.
    removeWhere(this.fetched, (f) => f.splats === splats);
    removeWhere(this.lodTreeUpdates, (u) => u.splats === splats);
    removeWhere(this.newUploads, (u) => freedPages.has(u.page));
    removeWhere(this.readyUploads, (u) => freedPages.has(u.page));
    // Fetches still in flight drop their chunk when they find themselves no
    // longer in `fetchers`. `fetchPriority` is stale until the next traverse,
    // so autoDrive must not start new fetches from it either.
    removeWhere(this.fetchers, (f) => {
      if (f.splats !== splats) return false;
      f.controller.abort();
      return true;
    });
    removeWhere(this.fetchPriority, (p) => p.splats === splats);
    // Stop drawing indices into pages that no longer hold these splats.
    splats.clear();
  }

  private uploadPage(
    page: number,
    packedArray: Uint32Array,
    shArrays: Array<Uint32Array>,
    extArray?: Uint32Array,
  ) {
    const pageBase = page * PAGE_SPLATS;

    uploadTextureLayer(this.packedTexture, page, pageBase * 4, packedArray);

    if (extArray) {
      uploadTextureLayer(this.extTexture, page, pageBase * 4, extArray);
    }

    // With extSplats SH3 spans two textures: four arrays, three degrees.
    this.curSh = Math.max(this.curSh, Math.min(shArrays.length, 3));
    this.ensureShTextures(shArrays.length);

    for (let i = 0; i < shArrays.length; i++) {
      const array = shArrays[i];
      const elementsPerSplat =
        this.shTextures[i].value.format === THREE.RGIntegerFormat ? 2 : 4;
      uploadTextureLayer(
        this.shTextures[i],
        page,
        pageBase * elementsPerSplat,
        array,
      );
    }
  }

  private newUint32ArrayTexture(
    elementsPerSplat: 2 | 4,
  ): THREE.DataArrayTexture {
    const data = new Uint32Array(
      this.maxPages * PAGE_WIDTH * PAGE_HEIGHT * elementsPerSplat,
    );
    const texture = new THREE.DataArrayTexture(
      data,
      PAGE_WIDTH,
      PAGE_HEIGHT,
      this.maxPages,
    );
    texture.format =
      elementsPerSplat === 2 ? THREE.RGIntegerFormat : THREE.RGBAIntegerFormat;
    texture.type = THREE.UnsignedIntType;
    texture.internalFormat = elementsPerSplat === 2 ? "RG32UI" : "RGBA32UI";
    texture.needsUpdate = true;
    // Avoid initial upload of empty/null data
    texture.source.dataReady = false;
    this.renderer.initTexture(texture);
    return texture;
  }

  driveFetchers() {
    // Reconcile only externally managed cuts. Legacy Spark traversal keeps its
    // own priorities, and committed coverage is included in the explicit set.
    if (this.explicitRequests) {
      const now = performance.now();
      for (const fetcher of this.fetchers) {
        if (this.explicitRequests.get(fetcher.splats)?.has(fetcher.chunk)) {
          fetcher.obsoleteAt = undefined;
        } else {
          fetcher.obsoleteAt ??= now;
          if (now - fetcher.obsoleteAt < this.staleFetchGraceMs) continue;
          fetcher.controller.abort();
        }
      }
    }
    const needed = [];
    const overflow = [];
    let numPages = 0;

    for (const { splats, chunk } of this.fetchPriority) {
      if (this.explicitRequests && this.pageFailed(splats, chunk)) continue;
      const pageLru = this.getSplatsChunk(splats, chunk);
      if (pageLru) {
        if (numPages >= this.maxPages) {
          overflow.push(pageLru);
        } else {
          needed.push(pageLru);
        }
        numPages += 1;
        continue;
      }

      if (
        this.fetched.some(
          ({ splats: s, chunk: c }) => splats === s && chunk === c,
        ) ||
        this.fetchers.some(
          ({ splats: s, chunk: c }) => splats === s && chunk === c,
        )
      ) {
        numPages += 1;
        continue;
      }

      const downloading = this.fetchers.filter(f => !f.decoding).length;
      if (numPages < this.maxPages && downloading < this.numFetchers
        && this.fetchers.length < this.numFetchers + this.numDecodeAhead) {
        numPages += 1;

        // Add self to active fetchers list
        const fetcher = { splats, chunk, controller: new AbortController(), decoding: false };
        this.fetchers.push(fetcher);

        const promise = splats
          .fetchDecodeChunk(chunk, fetcher.controller.signal, this.numDecodeAhead > 0 ? () => {
            fetcher.decoding = true;
            // Keep the job for deduplication/cancellation, but free its download
            // slot. The total job cap bounds queued page buffers under slow decode.
            if (this.autoDrive || this.explicitRequests) this.driveFetchers();
          } : undefined)
          .then(
            async (data) => {
              // Drop the chunk if the originating PagedSplats was disposed, or
              // removed from the pager, while the fetch was in flight.
              if (
                splats.abortController.signal.aborted ||
                fetcher.controller.signal.aborted ||
                !this.fetchers.includes(fetcher)
              ) {
                return;
              }

              // Place data in ready queue and remove self from active fetchers list
              this.pageFailures.get(splats)?.delete(chunk);
              this.fetched.push({ splats, chunk, data });
              if (this.fetchPause > 0) {
                await new Promise((resolve) =>
                  setTimeout(resolve, this.fetchPause),
                );
              }
            },
            async (error) => {
              // An AbortError can be expected in case the originating PagedSplat has been disposed.
              if (fetcher.controller.signal.aborted || splats.abortController.signal.aborted ||
                  !this.fetchers.includes(fetcher)) return;
              if (this.explicitRequests) {
                if (!this.explicitRequests.get(splats)?.has(chunk)) return;
                let failures = this.pageFailures.get(splats);
                if (!failures) this.pageFailures.set(splats, failures = new Map());
                const attempts = (failures.get(chunk) ?? 0) + 1;
                failures.set(chunk, attempts);
                if (attempts >= 3) {
                  console.warn("City page retries exhausted", chunk, error);
                  return;
                }
                await new Promise(resolve => setTimeout(resolve, 250 * 2 ** (attempts - 1)));
                return;
              }
              if (error.name === "AbortError") return;
              console.warn(error);
              // NOTE: backoff is needed as the fetchPriority needs to change before
              //       reattempting makes sense. The SparkRenderer is responsible for this.
              const backoff = 250 + 500 * Math.random();
              await new Promise((resolve) => setTimeout(resolve, backoff));
            },
          )
          .finally(() => {
            // Remove this fetcher from active fetchers list, unless
            // removeSplats already did
            const fetchIndex = this.fetchers.indexOf(fetcher);
            if (fetchIndex >= 0) {
              this.fetchers[fetchIndex] =
                this.fetchers[this.fetchers.length - 1];
              this.fetchers.length--;
            }

            this.processFetched();
            this.onUpdate?.();
          });

        promise.then((data) => {
          if (this.autoDrive) {
            this.driveFetchers();
          }
        });
      }
    }

    // Update LRU ordering in reverse priority order
    const now = performance.now();

    for (const pageLru of overflow.reverse()) {
      pageLru.lru = now;
      this.pageLru.delete(pageLru);
      this.pageLru.add(pageLru);
    }

    // Create set of pages not needed
    const extraPages = new Set(this.pageLru);
    for (const pageLru of needed.reverse()) {
      extraPages.delete(pageLru);

      pageLru.lru = now;
      this.pageLru.delete(pageLru);
      this.pageLru.add(pageLru);
    }
    // Reclaim never-displayed intermediate pages first when a zoom reverses.
    // All cached pages remain reclaimable; active requests are excluded above.
    this.freeablePages = Array.from(extraPages)
      .sort((a, b) => Number(!!a.presented) - Number(!!b.presented))
      .map(({ page }) => page);
  }

  private allocateFreeable(): number | undefined {
    const page = this.freeablePages.shift();
    if (page === undefined) {
      // No freeable pages available
      return undefined;
    }

    const splatsChunk = this.pageToSplatsChunk[page];
    if (!splatsChunk) {
      throw new Error(`splatsChunk not found for page: ${page}`);
    }

    const { splats, chunk } = splatsChunk;
    this.removeSplatsChunkPage(splats, chunk, page);
    this.lodTreeUpdates.push({
      splats,
      page,
      chunk,
      numSplats: PAGE_SPLATS,
    });
    return page;
  }

  private processFetched() {
    const now = performance.now();
    while (true) {
      const fetched = this.fetched.shift();
      if (!fetched) {
        break;
      }
      const { splats, chunk, data } = fetched;
      if (this.explicitRequests && !this.explicitRequests.get(splats)?.has(chunk)) {
        continue;
      }

      let page = this.allocatePage();
      if (page === undefined) {
        page = this.allocateFreeable();
        if (page === undefined) {
          // No pages available, stop for now
          this.fetched.unshift(fetched);
          return;
        }
      }

      const residency = this.insertSplatsChunkPage(splats, chunk, page, now);
      const { numSplats, extra } = data;
      residency.numSplats = numSplats;
      this.lodTreeUpdates.push({
        splats,
        page,
        chunk,
        numSplats,
        lodTree: extra.lodTree as Uint32Array,
      });

      if (isExtResult(data, this.extSplats)) {
        const extArrays = data.extArrays;
        const packedArray = extArrays[0];
        const extArray = extArrays[1];
        const shArrays = [
          data.extra.sh1 as Uint32Array,
          data.extra.sh2 as Uint32Array,
          data.extra.sh3a as Uint32Array,
          data.extra.sh3b as Uint32Array,
        ];
        // findIndex returns -1 when all SH arrays are present — keep the full list
        // (Array.length = -1 throws a RangeError)
        const firstMissingSh = shArrays.findIndex((sh) => !sh);
        if (firstMissingSh >= 0) shArrays.length = firstMissingSh;
        this.newUploads.push({
          page,
          numSplats,
          packedArray,
          extArray,
          shArrays,
        });
      } else {
        const packedArray = data.packedArray;
        const shArrays = [
          data.extra.sh1 as Uint32Array,
          data.extra.sh2 as Uint32Array,
          data.extra.sh3 as Uint32Array,
        ];
        // findIndex returns -1 when all SH arrays are present — keep the full list
        // (Array.length = -1 throws a RangeError)
        const firstMissingSh = shArrays.findIndex((sh) => !sh);
        if (firstMissingSh >= 0) shArrays.length = firstMissingSh;
        this.newUploads.push({
          page,
          numSplats,
          packedArray,
          shArrays,
        });
      }
    }
  }

  processUploads() {
    while (true) {
      const upload = this.readyUploads.shift();
      if (!upload) {
        break;
      }
      const { page, numSplats, packedArray, extArray, shArrays } = upload;
      const uploadStart = this.onLoadProfile ? performance.now() : 0;
      this.uploadPage(page, packedArray, shArrays, extArray);
      const splatsChunk = this.pageToSplatsChunk[page];
      if (splatsChunk) {
        this.onLoadProfile?.({ stage: "upload_submit_cpu", start: uploadStart,
          duration: performance.now() - uploadStart,
          url: splatsChunk.splats.rootUrl ?? "", chunk: splatsChunk.chunk });
        const residency = this.getSplatsChunk(
          splatsChunk.splats,
          splatsChunk.chunk,
        );
        if (residency?.page === page) {
          residency.numSplats = numSplats;
          residency.uploaded = true;
        }
      }
    }
  }

  /** True while chunk requests are in flight. */
  isFetching() {
    return this.fetchers.length > 0;
  }

  /**
   * True while fetched chunks, uploads, or tree updates wait for Spark to
   * consume them. Uploads already handed to Spark (flushed by its next LoD
   * traverse via processUploads) are not counted.
   */
  hasQueued() {
    return (
      this.fetched.length > 0 ||
      this.newUploads.length > 0 ||
      this.lodTreeUpdates.length > 0
    );
  }

  /** True while chunks are being fetched or are waiting to be paged in. */
  isPending() {
    return this.isFetching() || this.hasQueued();
  }

  consumeLodTreeUpdates() {
    const updates = this.lodTreeUpdates;
    this.lodTreeUpdates = [];

    this.readyUploads.push(...this.newUploads);
    this.newUploads = [];
    return updates;
  }

  static emptyUint32x4 = (() => {
    const { width, height, depth, maxSplats } = getTextureSize(1);
    const emptyArray = new Uint32Array(maxSplats * 4);
    const texture = new THREE.DataArrayTexture(
      emptyArray,
      width,
      height,
      depth,
    );
    texture.format = THREE.RGBAIntegerFormat;
    texture.type = THREE.UnsignedIntType;
    texture.internalFormat = "RGBA32UI";
    texture.needsUpdate = true;
    return texture;
  })();

  static emptyUint32x2 = (() => {
    const { width, height, depth, maxSplats } = getTextureSize(1);
    const emptyArray = new Uint32Array(maxSplats * 2);
    const texture = new THREE.DataArrayTexture(
      emptyArray,
      width,
      height,
      depth,
    );
    texture.format = THREE.RGIntegerFormat;
    texture.type = THREE.UnsignedIntType;
    texture.internalFormat = "RG32UI";
    texture.needsUpdate = true;
    return texture;
  })();

  static emptyIndicesTexture = (() => {
    const emptyArray = new Uint32Array(4096 * 4);
    const texture = new THREE.DataTexture(emptyArray, 4096, 1);
    texture.format = THREE.RGBAIntegerFormat;
    texture.type = THREE.UnsignedIntType;
    texture.internalFormat = "RGBA32UI";
    texture.needsUpdate = true;
    return texture;
  })();

  static emptyPackedTexture = this.emptyUint32x4;
  static emptyExtTexture = this.emptyUint32x4;
  static emptyShTextures = [
    this.emptyUint32x2,
    this.emptyUint32x4,
    this.emptyUint32x4,
  ] as const;
  static emptyExtShTextures = [
    this.emptyUint32x4,
    this.emptyUint32x4,
    this.emptyUint32x4, // SH3A
    this.emptyUint32x4, // SH3B
  ] as const;
}

// Convenience function to distinguish ExtResult and PackedResult
function isExtResult(
  data: ExtResult | PackedResult,
  extSplats: boolean,
): data is ExtResult {
  return extSplats;
}

function uploadTextureLayer(
  texture: DynoUsampler2DArray<string, THREE.DataArrayTexture>,
  layer: number,
  dstOffset: number,
  data: Uint32Array,
) {
  const array = texture.value.image.data;
  array.subarray(dstOffset, dstOffset + data.length).set(data);

  texture.value.addLayerUpdate(layer);
  texture.value.needsUpdate = true;
  texture.value.source.dataReady = true;
}

async function fetchRange({
  url,
  requestHeader,
  withCredentials,
  offset,
  bytes,
  signal,
}: {
  url: string;
  requestHeader?: Record<string, string>;
  withCredentials?: boolean;
  offset?: number;
  bytes?: number;
  signal?: AbortSignal;
}): Promise<Uint8Array> {
  const request = new Request(url, {
    headers: requestHeader ? new Headers(requestHeader) : undefined,
    credentials: withCredentials ? "include" : "same-origin",
    signal,
  });
  if (offset !== undefined && bytes !== undefined) {
    request.headers.set("Range", `bytes=${offset}-${offset + bytes - 1}`);
  }
  const response = await fetch(request);
  if (!response.ok || !response.body) {
    throw new Error(
      `Failed to fetch "${url}": ${response.status} ${response.statusText}`,
    );
  }
  return new Uint8Array(await response.arrayBuffer());
}
