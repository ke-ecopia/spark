import { inflateSync } from "fflate";

const align = (x: number) => Math.ceil(x / 8) * 8;

// Restore only the compact fields; the other (possibly deflated) fields
// remain byte-identical. The existing palette decoder and WASM stay unchanged.
function expandCompact(input: Uint8Array, size: number, h: any): Uint8Array {
  const start = 16 + align(size);
  const n = h.count;
  if (!Number.isInteger(n) || n < 1 || n > 65536 ||
      !Number.isInteger(h.payloadBytes) || h.payloadBytes < 0 ||
      start + h.payloadBytes !== input.length ||
      new DataView(input.buffer, input.byteOffset + start - 8, 8).getUint32(0, true) !== h.payloadBytes ||
      !Array.isArray(h.properties) || h.properties.length > 16) {
    throw new Error("Invalid compact page");
  }
  function unpack(p: any, bytes: Uint8Array, length: number) {
    if (p.compression === "gz") {
      // One spare byte also catches streams exceeding the declared count.
      bytes = inflateSync(bytes, { out: new Uint8Array(length + 1) });
      delete p.compression;
    }
    if (p.compression || bytes.length !== length) throw new Error("Invalid compact field");
    return bytes;
  }
  let offset = 0;
  let cursor = 0;
  const fields: Uint8Array[] = [];
  for (const p of h.properties) {
    if (p.offset !== cursor || !Number.isInteger(p.bytes) || p.bytes < 0 ||
        cursor + p.bytes > h.payloadBytes) throw new Error("Invalid compact offset");
    let data: Uint8Array = input.subarray(start + cursor, start + cursor + p.bytes);
    cursor += align(p.bytes);
    const delta = p.encoding === "u16_delta_lebytes";
    if (p.encoding === "u16_lebytes" || delta) {
      if (p.property !== "center" || offset !== 0 ||
          ![p.origin, p.step].every(a => Array.isArray(a) && a.length === 3 && a.every(Number.isFinite)) ||
          p.step.some((x: number) => x < 0)) throw new Error("Invalid position grid");
      const q = unpack(p, data, 6*n);
      data = new Uint8Array(12*n);
      const view = new DataView(data.buffer);
      for (let d = 0; d < 3; ++d) {
        const origin = p.origin[d], step = p.step[d];
        if (!Number.isFinite(Math.fround(origin + step * 65535))) throw new Error("Invalid position span");
        let value = 0;
        for (let i = 0; i < n; ++i) {
          const j = d*n+i;
          const word = q[j] | (q[3*n+j] << 8);
          value = delta ? (value + word) & 65535 : word;
          view.setFloat32(4*j, origin + Math.fround(value * step), true);
        }
      }
      p.encoding = "f32";
      delete p.origin;
      delete p.step;
    } else if (p.encoding === "u8_s8" || p.encoding === "split16_s8") {
      const k = p.entries;
      const narrow = p.encoding === "u8_s8";
      if (p.property !== "sh_vq1" || h.maxSh !== 3 || p !== h.properties[h.properties.length-1] ||
          !Number.isInteger(k) || k < 1 || k > n || narrow !== (k <= 256)) {
        throw new Error("Invalid compact palette");
      }
      const labels = narrow ? n : 2*n;
      const src = unpack(p, data, labels + 45*k);
      data = new Uint8Array(n*2 + 45*k);
      for (let i = 0; i < n; ++i) {
        data[2*i] = src[i];
        if (!narrow) data[2*i+1] = src[n+i];
      }
      data.set(src.subarray(labels), n*2);
      p.encoding = "u16_s8";
    }
    p.bytes = data.length;
    p.offset = offset;
    offset += align(data.length);
    fields.push(data);
  }
  if (cursor !== h.payloadBytes) throw new Error("Invalid compact payload");
  h.payloadBytes = offset;
  const meta = new TextEncoder().encode(JSON.stringify(h));
  const base = 16 + align(meta.length);
  const out = new Uint8Array(base + offset);
  const dest = new DataView(out.buffer);
  dest.setUint32(0, 0x52414443);
  dest.setUint32(4, meta.length, true);
  dest.setUint32(base-8, offset, true);
  out.set(meta, 8);
  fields.forEach((data, i) => out.set(data, base + h.properties[i].offset));
  return out;
}

// City pages carry their own SH3 palette. Expand to ordinary planar S8
// properties before WASM so decoding never depends on another page.
export function expandPageSh(input: Uint8Array): Uint8Array {
  if (input.length < 8) return input;
  let view = new DataView(input.buffer, input.byteOffset, input.length);
  if (view.getUint32(0) !== 0x52414443) return input; // RADC
  let size = view.getUint32(4, true);
  if (size > input.length - 8) throw new Error("Invalid RADC header");
  const text = new TextDecoder().decode(input.subarray(8, 8 + size));
  const compact = /"(u16_delta_lebytes|u16_lebytes|u8_s8|split16_s8)"/.test(text);
  const palette = text.includes('"sh_vq1"');
  if (!compact && !palette) return input;
  const header = JSON.parse(text);
  if (compact) {
    input = expandCompact(input, size, header);
    if (!palette) return input;
    view = new DataView(input.buffer);
    size = view.getUint32(4, true);
  }
  const prop = header.properties.pop();
  const n = header.count;
  const k = prop.entries;
  const start = 16 + align(size);
  const offset = prop.offset;
  const bytes = 2 * n + 45 * k;
  if (
    header.maxSh !== 3 || prop.property !== "sh_vq1" ||
    prop.encoding !== "u16_s8" || prop.compression ||
    !Number.isInteger(n) || n < 1 || n > 65536 ||
    !Number.isInteger(k) || k < 1 || k > n ||
    !Number.isInteger(offset) || offset < 0 || offset % 8 ||
    prop.bytes !== bytes || header.payloadBytes !== offset + align(bytes) ||
    start + header.payloadBytes !== input.length ||
    !Array.isArray(prop.maxima) || prop.maxima.length !== 3 ||
    !prop.maxima.every((v: number) => Number.isFinite(v) && v > 0)
  ) throw new Error("Invalid SH palette");
  let length = offset;
  const widths = [9, 15, 21];
  for (const [i, width] of widths.entries()) {
    const max = prop.maxima[i];
    header.properties.push({
      property: "sh" + (i + 1), encoding: "s8", offset: length,
      bytes: width * n, min: -max, max,
    });
    length += align(width * n);
  }
  header.payloadBytes = length;
  const meta = new TextEncoder().encode(JSON.stringify(header));
  const base = 16 + align(meta.length);
  const out = new Uint8Array(base + length);
  const dst = new DataView(out.buffer);
  dst.setUint32(0, 0x52414443);
  dst.setUint32(4, meta.length, true);
  out.set(meta, 8);
  dst.setUint32(base - 8, length, true);
  out.set(input.subarray(start, start + offset), base);
  const labels = start + offset;
  const book = labels + n * 2;
  const indices = new Uint32Array(n);
  for (let i = 0; i < n; ++i) {
    const code = view.getUint16(labels + 2 * i, true);
    if (code >= k) throw new Error("Invalid SH label");
    indices[i] = book + code * 45;
  }
  // Keep a block of palette rows hot while writing RGB planes together.
  let pos = base + offset;
  let component = 0;
  for (const width of widths) {
    expandBand(input, indices, out, pos, component, width);
    component += width;
    pos += align(width * n);
  }
  return out;
}

function expandBand(
  input: Uint8Array, indices: Uint32Array, out: Uint8Array,
  pos: number, component: number, width: number,
) {
  const n = indices.length;
  for (let block = 0; block < n; block += 512) {
    const end = Math.min(n, block + 512);
    for (let j = 0; j < width; j += 3) {
      const plane = pos + j * n;
      for (let i = block; i < end; ++i) {
        const k = indices[i] + component + j;
        out[plane + i] = input[k];
        out[plane + i + n] = input[k + 1];
        out[plane + i + 2 * n] = input[k + 2];
      }
    }
  }
}
