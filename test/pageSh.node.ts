import assert from "node:assert/strict";
import { test } from "node:test";
import { deflateRawSync } from "node:zlib";
import { expandPageSh } from "../src/pageSh";

function fixture() {
  const meta = new TextEncoder().encode(JSON.stringify({
    count: 3, base: 65536, maxSh: 3, payloadBytes: 96,
    properties: [{ property: "sh_vq1", entries: 2, encoding: "u16_s8",
      offset: 0, bytes: 96, maxima: [1, 2, 3] }],
  }));
  const offset = 16 + Math.ceil(meta.length / 8) * 8;
  const buf = new Uint8Array(offset + 96);
  const view = new DataView(buf.buffer);
  view.setUint32(0, 0x52414443);
  view.setUint32(4, meta.length, true);
  buf.set(meta, 8);
  view.setUint32(offset - 8, 96, true);
  buf.set([1, 0, 0, 0, 1, 0], offset);
  for (let i = 0; i < 90; i++) buf[offset + 6 + i] = i + 120;
  return buf;
}

test("standalone nonzero page restores signed bytes, order and band padding", () => {
  const out = expandPageSh(fixture());
  const len = new DataView(out.buffer).getUint32(4, true);
  const h = JSON.parse(new TextDecoder().decode(out.subarray(8, 8 + len)));
  assert.equal(h.base, 65536);
  const base = 16 + Math.ceil(len / 8) * 8;
  assert.equal(out.length, base + 144);
  let j = 0;
  for (const [i, width] of [9, 15, 21].entries()) {
    const p = h.properties[i];
    assert.equal(p.max, i + 1);
    for (let c = 0; c < width; c++, j++) {
      const start = base + p.offset + 3 * c;
      assert.deepEqual([...out.slice(start, start + 3)], [165+j, 120+j, 165+j]);
    }
  }
  assert.equal(expandPageSh(out), out);
});

test("invalid palettes fail before WASM", () => {
  const buf = fixture();
  buf[buf.length - 96] = 2;
  assert.throws(() => expandPageSh(buf), /Invalid SH label/);
  assert.throws(() => expandPageSh(buf.slice(0, -1)), /Invalid SH palette/);
});

function page(n: number, property: object, payload: Uint8Array) {
  const size = Math.ceil(payload.length / 8)*8;
  const meta = new TextEncoder().encode(JSON.stringify({
    count: n, maxSh: 3, payloadBytes: size,
    properties: [{offset: 0, bytes: payload.length, ...property}],
  }));
  const start = 16 + Math.ceil(meta.length / 8)*8;
  const data = new Uint8Array(start+size);
  const view = new DataView(data.buffer);
  view.setUint32(0, 0x52414443);
  view.setUint32(4, meta.length, true);
  data.set(meta, 8);
  view.setUint32(start-8, size, true);
  data.set(payload, start);
  return data;
}

test("UInt16 position planes expand in WASM axis order, including flat axes", () => {
  const prop = {property: "center", encoding: "u16_lebytes", compression: "gz",
    origin: [-1, 1, 3], step: [0.25, 0, 0.5]};
  const packed = deflateRawSync(Uint8Array.of(0, 255, 0, 0, 2, 3, 0, 255, 0, 0, 1, 0));
  const result = expandPageSh(page(2, prop, packed));
  const delta = deflateRawSync(Uint8Array.of(0, 255, 0, 0, 2, 1, 0, 255, 0, 0, 1, 255));
  assert.deepEqual(expandPageSh(page(2, {...prop, encoding:"u16_delta_lebytes"}, delta)), result);
  assert.deepEqual([...new Float32Array(result.buffer, result.length-24)], [-1, 16382.75, 1, 1, 132, 4.5]);
  assert.throws(() => expandPageSh(page(3, prop, packed)), /compact field/);
  assert.throws(() => expandPageSh(page(2, {...prop, step:[1,-1,0]}, packed)), /position grid/);
});

test("compact indices produce the same SH planes as the legacy palette", () => {
  for (const k of [256, 512]) {
    const book = Uint8Array.from({length: 45*k}, (_, i) => i%251);
    const labels = Uint16Array.from({length:k}, (_, i) => k-1-i);
    const prop = {property: "sh_vq1", entries:k, maxima:[1,2,3]};
    const raw = Buffer.concat([new Uint8Array(labels.buffer),book]);
    const low = Uint8Array.from(labels);
    const high = Uint8Array.from(labels, i => i>>8);
    const small = Buffer.concat(k===256 ? [low,book] : [low,high,book]);
    const compact = page(k, {...prop, encoding:k===256 ? "u8_s8" : "split16_s8",
      compression: "gz"}, deflateRawSync(small));
    assert.deepEqual(expandPageSh(compact),expandPageSh(page(k,{...prop,encoding:"u16_s8"},raw)));
  }
});
