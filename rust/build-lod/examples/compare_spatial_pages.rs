//! Isolated SH0 RAD re-paging experiment. Does not modify source publications.
use std::{fs, path::Path, time::Instant};
use anyhow::{ensure, Context};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use spark_lib::{decoder::{ChunkReceiver, MultiDecoder}, gsplat::GsplatArray,
    lod_frontier, rad::RadEncoder, tsplat::{Tsplat, TsplatArray}};

const CAPACITY: usize = 65536;

fn decode(bytes: &[u8]) -> anyhow::Result<GsplatArray> {
    let mut decoder = MultiDecoder::new(GsplatArray::new_capacity(0, 0), None, Some("page.radc"));
    decoder.push(bytes)?; decoder.finish()?;
    let splats = decoder.into_splats();
    ensure!(splats.max_sh_degree == 0 && !splats.has_children(), "Only child-free SH0 is supported");
    Ok(splats)
}

fn canonical_hash(splats: &GsplatArray) -> String {
    let mut records: Vec<[u32; 14]> = splats.splats.iter().map(|s| {
        let mut record = [0; 14];
        record[..3].copy_from_slice(&s.center.to_array().map(f32::to_bits));
        for (i, v) in std::iter::once(s.opacity).chain(s.rgb).chain(s.ln_scales).chain(s.quaternion).enumerate() {
            record[i + 3] = v.to_bits() as u32;
        }
        record
    }).collect();
    records.sort_unstable();
    let mut hash = Sha256::new();
    for record in records { for v in record { hash.update(v.to_le_bytes()); } }
    format!("{:x}", hash.finalize())
}

fn bounds(splats: &GsplatArray, indices: &[usize]) -> [f32; 6] {
    let mut b = [f32::INFINITY, f32::INFINITY, f32::INFINITY,
        f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
    for &i in indices {
        let s = splats.get(i);
        // Match the existing exporter: do not change support bounds in this A/B.
        let d = if s.opacity() > 1.0 { (s.opacity() * 4.0 - 3.0).min(5.0) } else { 1.0 };
        let radius = (3.0 + 0.7 * (d - 1.0)) * s.max_scale();
        for axis in 0..3 {
            b[axis] = b[axis].min(s.center()[axis] - radius);
            b[axis + 3] = b[axis + 3].max(s.center()[axis] + radius);
        }
    }
    b
}

fn main() -> anyhow::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    ensure!(args.len() == 3, "Usage: compare_spatial_pages input.pages.json NEW-output-directory");
    let input = Path::new(&args[1]); let out = Path::new(&args[2]);
    ensure!(!out.exists(), "Output directory already exists; source and previous experiments must remain untouched");
    let document: Value = serde_json::from_slice(&fs::read(input)?)?;
    let root_bytes = fs::read(input.parent().unwrap().join(document["rad_uri"].as_str().context("rad_uri")?))?;
    ensure!(root_bytes.starts_with(b"RAD0") && root_bytes.len() >= 8, "Invalid RAD header");
    let meta_len = u32::from_le_bytes(root_bytes[4..8].try_into()?) as usize;
    let meta: Value = serde_json::from_slice(root_bytes.get(8..8 + meta_len).context("Truncated header")?)?;
    ensure!(meta["splatEncoding"]["lodOpacity"] == false, "Experiment requires ordinary opacity");
    let mut source = GsplatArray::new_capacity(0, 0);
    let mut source_bytes = root_bytes.len();
    let mut source_hash = Sha256::new(); source_hash.update(&root_bytes);
    for page in document["pages"].as_array().context("pages")? {
        let bytes = fs::read(input.parent().unwrap().join(page["uri"].as_str().context("uri")?))?;
        ensure!(bytes.len() as u64 == page["byte_size"].as_u64().context("byte_size")?, "Page size mismatch");
        ensure!(format!("sha256:{:x}", Sha256::digest(&bytes)) == page["content_hash"].as_str().context("content_hash")?, "Page hash mismatch");
        source_hash.update(&bytes); source_bytes += bytes.len();
        source.splats.extend(decode(&bytes)?.splats);
    }
    ensure!(!source.splats.is_empty(), "Empty input");
    ensure!(source.len() as u64 == document["splat_count"].as_u64().context("splat_count")?, "Count mismatch");
    ensure!(source.splats.iter().all(|s| s.center.is_finite()), "Non-finite centers");
    fs::create_dir_all(out)?;
    let source_records = canonical_hash(&source);
    let indices: Vec<_> = (0..source.len()).collect();
    let scene_bounds = bounds(&source, &indices);
    let mut variants = Vec::new();
    for mode in ["morton", "partitioned", "partitioned_xy"] {
        let start = Instant::now();
        let ordered = if mode == "morton" { lod_frontier::spatially_order_indices(&source, &indices) }
            else { lod_frontier::spatially_partitioned_indices(&source, &indices, CAPACITY,
                if mode == "partitioned_xy" { 2 } else { 3 }) };
        let ordering_seconds = start.elapsed().as_secs_f64();
        let mut permutation = ordered.clone(); permutation.sort_unstable(); ensure!(permutation == indices, "Not a permutation");
        let page_bounds: Vec<_> = ordered.chunks(CAPACITY).map(|page| bounds(&source, page)).collect();
        let dir = out.join(mode); fs::create_dir(&dir)?;
        let mut encoder = RadEncoder::new(source.new_from_index_map(&ordered)).with_max_sh(0).with_lod_opacity(false);
        let mut root = Vec::new(); let start = Instant::now();
        let chunks = encoder.encode_with_chunks(&mut root, "splats-")?;
        let encode_seconds = start.elapsed().as_secs_f64();
        ensure!(chunks.len() == page_bounds.len(), "Page count changed");
        let mut decoded = GsplatArray::new_capacity(source.len(), 0);
        let mut pages = Vec::new(); let mut decode_seconds = 0.0;
        let mut package_bytes = root.len();
        for (chunk, (name, bytes)) in chunks.iter().enumerate() {
            let start = Instant::now(); let page = decode(bytes)?;
            decode_seconds += start.elapsed().as_secs_f64();
            ensure!(page.len() == (source.len() - chunk * CAPACITY).min(CAPACITY), "Page count mismatch");
            // Check post-encoding support too, keeping quantization from making
            // either experiment's manifest non-conservative.
            let local_indices: Vec<_> = (0..page.len()).collect();
            let encoded_bounds = bounds(&page, &local_indices);
            let mut bbox = page_bounds[chunk];
            for a in 0..3 { bbox[a] = bbox[a].min(encoded_bounds[a]); bbox[a+3] = bbox[a+3].max(encoded_bounds[a+3]); }
            pages.push(json!({"chunk":chunk,"uri":name,"byte_size":bytes.len(),"splat_count":page.len(),
                "content_bbox":bbox,"content_hash":format!("sha256:{:x}",Sha256::digest(bytes))}));
            decoded.splats.extend(page.splats); package_bytes += bytes.len(); fs::write(dir.join(name), bytes)?;
        }
        fs::write(dir.join("splats.rad"), &root)?;
        let manifest = json!({"schema_version":1,"rad_uri":"splats.rad","bounds_space":"payload_local",
            "page_capacity":CAPACITY,"page_count":pages.len(),"splat_count":source.len(),"rad_byte_size":root.len(),"pages":pages});
        fs::write(dir.join("splats.pages.json"), serde_json::to_vec_pretty(&manifest)?)?;
        let canonical = canonical_hash(&decoded);
        let mut probes = Vec::new();
        // Fixed 8x8 XY regions across the same source bounds, full height. These
        // are spatial request proxies, not camera frusta or browser measurements.
        for y in 0..8 { for x in 0..8 {
            let mut q = scene_bounds;
            for (axis, cell) in [(0,x),(1,y)] {
                let step = (scene_bounds[axis+3] - scene_bounds[axis]) / 8.0;
                q[axis] = scene_bounds[axis] + step * cell as f32; q[axis+3] = q[axis] + step;
            }
            let mut hits = 0; let mut bytes = 0;
            for p in &pages {
                let b: [f32;6] = serde_json::from_value(p["content_bbox"].clone())?;
                if (0..3).all(|a| b[a] <= q[a+3] && b[a+3] >= q[a]) { hits+=1; bytes+=p["byte_size"].as_u64().unwrap(); }
            }
            probes.push(json!({"x":x,"y":y,"pages":hits,"bytes":bytes}));
        }}
        variants.push(json!({"mode":mode,"ordering_seconds":ordering_seconds,"encode_seconds":encode_seconds,
            "decode_seconds":decode_seconds,"package_bytes":package_bytes,"pages":pages.len(),
            "canonical_decoded_sha256":canonical,"matches_source_decoded":canonical==source_records,"probes":probes}));
    }
    ensure!(variants.iter().all(|v| variants[0]["canonical_decoded_sha256"] == v["canonical_decoded_sha256"]), "Decoded A/B attributes differ");
    let report = json!({"source":input,"source_package_bytes":source_bytes,"source_package_sha256":format!("{:x}",source_hash.finalize()),
        "splats":source.len(),"page_capacity":CAPACITY,"exact_decoded_ab_match":true,"variants":variants,
        "notes":"Same decoded source; no aggregation/inflation/rebasing. Both variants re-encode through standard RAD. Check matches_source_decoded before interpreting source fidelity. Single-run CPU timings exclude IO/hash/bounds. Probes are not actual camera requests. No production paths changed."});
    fs::write(out.join("report.json"),serde_json::to_vec_pretty(&report)?)?;
    println!("{}",json!({"output":out,"splats":source.len(),"exact_decoded_ab_match":true}));
    Ok(())
}
