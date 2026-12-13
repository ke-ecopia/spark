import * as THREE from "three";
import type { SplatSource } from "./SplatMesh";
import { type ExtResult, type PackedResult, type RadMeta, type SplatEncoding, SplatFileType } from "./defines";
import * as dyno from "./dyno";
export interface PagedSplatsOptions {
    pager?: SplatPager;
    rootUrl?: string;
    requestHeader?: Record<string, string>;
    withCredentials?: boolean;
    fileBytes?: Uint8Array;
    fileType?: SplatFileType;
    maxSh?: number;
}
export declare class PagedSplats implements SplatSource {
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
    radMetaPromise?: Promise<{
        meta: RadMeta;
        chunksStart: number;
    }>;
    dynoNumSplats: dyno.DynoInt<"numSplats">;
    dynoIndices: dyno.DynoUsampler2D<"indices", THREE.DataTexture>;
    rgbMinMaxLnScaleMinMax: dyno.DynoVec4<THREE.Vector4, "rgbMinMaxLnScaleMinMax">;
    lodOpacity: dyno.DynoBool<"lodOpacity">;
    dynoNumSh: dyno.DynoInt<"numSh">;
    shMax: dyno.DynoVec3<THREE.Vector3, "shMax">;
    readonly abortController: AbortController;
    constructor(options: PagedSplatsOptions);
    dispose(): void;
    setMaxSh(maxSh: number): void;
    getRadMeta(): Promise<{
        meta: RadMeta;
        chunksStart: number;
    }>;
    chunkUrl(chunk: number): string;
    fetchDecodeChunk(chunk: number, requestSignal?: AbortSignal, onDownloaded?: () => void): Promise<PackedResult | ExtResult>;
    /** Draw nothing until the next update(), keeping the indices texture allocated. */
    clear(): void;
    update(numSplats: number, indices: Uint32Array): void;
    prepareFetchSplat(): void;
    getNumSplats(): number;
    hasRgbDir(): boolean;
    getNumSh(): number;
    fetchSplat({ index, viewOrigin, }: {
        index: dyno.DynoVal<"int">;
        viewOrigin?: dyno.DynoVal<"vec3">;
    }): dyno.DynoVal<typeof dyno.Gsplat>;
    forEachSplat(callback: (index: number, center: THREE.Vector3, scales: THREE.Vector3, quaternion: THREE.Quaternion, opacity: number, color: THREE.Color) => void): void;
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
export interface SplatPageRequest {
    splats: PagedSplats;
    chunk: number;
    /** Prefer caching displayed coverage over speculative pages; never pins a page. */
    retainInCache?: boolean;
}
export interface SplatPageRequestStatus {
    requestedPages: number;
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
export declare class SplatPager {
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
    fetchPause: number;
    staleFetchGraceMs: number;
    onLoadProfile?: (event: {
        stage: string;
        start: number;
        duration: number;
        url: string;
        chunk: number;
        bytes?: number;
    }) => void;
    splatsChunkToPage: Map<PagedSplats, (SplatPageResidency | undefined)[]>;
    pageToSplatsChunk: ({
        splats: PagedSplats;
        chunk: number;
        time: number;
    } | undefined)[];
    private readonly pageFreelist;
    private readonly pageLru;
    private freeablePages;
    private newUploads;
    private readonly readyUploads;
    lodTreeUpdates: {
        splats: PagedSplats;
        page: number;
        chunk: number;
        numSplats: number;
        lodTree?: Uint32Array;
    }[];
    private readonly fetchers;
    private readonly fetched;
    fetchPriority: SplatPageRequest[];
    private explicitRequests?;
    private explicitDrawSignatures;
    packedTexture: dyno.DynoUsampler2DArray<"packedTexture", THREE.DataArrayTexture>;
    extTexture: dyno.DynoUsampler2DArray<"extTexture", THREE.DataArrayTexture>;
    readonly shTextures: [
        dyno.DynoUsampler2DArray<"sh1", THREE.DataArrayTexture>,
        dyno.DynoUsampler2DArray<"sh2", THREE.DataArrayTexture>,
        dyno.DynoUsampler2DArray<"sh3", THREE.DataArrayTexture>,
        dyno.DynoUsampler2DArray<"sh3b", THREE.DataArrayTexture>
    ];
    readIndex: dyno.DynoBlock<{
        index: "int";
        numSplats: "int";
        indices: "usampler2D";
    }, {
        index: "int";
    }>;
    readSplat: dyno.DynoBlock<{
        index: "int";
        rgbMinMaxLnScaleMinMax: "vec4";
        lodOpacity: "bool";
    }, {
        gsplat: typeof dyno.Gsplat;
    }>;
    readSplatExt: dyno.DynoBlock<{
        index: "int";
    }, {
        gsplat: typeof dyno.Gsplat;
    }>;
    readSplatDir: dyno.DynoBlock<{
        index: "int";
        rgbMinMaxLnScaleMinMax: "vec4";
        lodOpacity: "bool";
        viewOrigin: "vec3";
        numSh: "int";
        shMax: "vec3";
    }, {
        gsplat: typeof dyno.Gsplat;
    }>;
    readSplatExtDir: dyno.DynoBlock<{
        index: "int";
        viewOrigin: "vec3";
        numSh: "int";
    }, {
        gsplat: typeof dyno.Gsplat;
    }>;
    constructor(options: SplatPagerOptions);
    dispose(): void;
    private ensureShTextures;
    private allocatePage;
    getSplatsChunk(splats: PagedSplats, chunk: number): SplatPageResidency | undefined;
    /**
     * Drive an explicit page working set without invoking Spark's logical-tree
     * traversal. Requests are ordered by priority and share this pager's GPU pool.
     */
    setPageRequests(requests: SplatPageRequest[]): SplatPageRequestStatus;
    private insertSplatsChunkPage;
    private removeSplatsChunkPage;
    removeSplats(splats: PagedSplats): void;
    private uploadPage;
    private newUint32ArrayTexture;
    driveFetchers(): void;
    private allocateFreeable;
    private processFetched;
    processUploads(): void;
    /** True while chunk requests are in flight. */
    isFetching(): boolean;
    /**
     * True while fetched chunks, uploads, or tree updates wait for Spark to
     * consume them. Uploads already handed to Spark (flushed by its next LoD
     * traverse via processUploads) are not counted.
     */
    hasQueued(): boolean;
    /** True while chunks are being fetched or are waiting to be paged in. */
    isPending(): boolean;
    consumeLodTreeUpdates(): {
        splats: PagedSplats;
        page: number;
        chunk: number;
        numSplats: number;
        lodTree?: Uint32Array;
    }[];
    static emptyUint32x4: THREE.DataArrayTexture;
    static emptyUint32x2: THREE.DataArrayTexture;
    static emptyIndicesTexture: THREE.DataTexture;
    static emptyPackedTexture: THREE.DataArrayTexture;
    static emptyExtTexture: THREE.DataArrayTexture;
    static emptyShTextures: readonly [THREE.DataArrayTexture, THREE.DataArrayTexture, THREE.DataArrayTexture];
    static emptyExtShTextures: readonly [THREE.DataArrayTexture, THREE.DataArrayTexture, THREE.DataArrayTexture, THREE.DataArrayTexture];
}
export {};
