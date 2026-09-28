use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};

use sha2::{Digest, Sha256};
use spark_lib::{chunk_tree, lod_frontier, sh_clustering};
use spark_lib::decoder::{SplatEncoding, SplatGetter, SplatReceiver};
use spark_lib::rad::RadEncoder;
mod aggregation_tile;
use spark_lib::{
    decoder::{ChunkReceiver, MultiDecoder},
    gsplat::GsplatArray,
    csplat::CsplatArray,
    tsplat::{Tsplat, TsplatMut, TsplatArray},
    tiny_lod,
    bhatt_lod,
    spz::SpzEncoder,
};

#[cfg(feature = "gpu")]
use crate::gpu_sh_clustering::GpuFindNearestClusters;

#[cfg(feature = "gpu")]
mod gpu_sh_clustering;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum BuildLodOutput {
    #[default]
    Rad,
    RadChunked,
    Spz,
    SpzChunked,
}

impl BuildLodOutput {
    fn is_rad(&self) -> bool {
        matches!(self, BuildLodOutput::Rad | BuildLodOutput::RadChunked)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum BuildLodTsplat {
    #[default]
    Gsplat,
    Csplat,
}

#[derive(Clone, Copy, Debug, Default)]
enum BuildLodMethod {
    TinyLod { lod_base: f32 },
    BhattLod { lod_base: f32 },
    Quick,
    #[default]
    Quality,
}

#[derive(Clone, Debug)]
struct FrontierLevel {
    label: String,
    max_feature_size: f32,
}

#[derive(Clone, Debug, Default)]
struct BuildLodOptions {
    unlod: bool,
    tsplat: BuildLodTsplat,
    method: BuildLodMethod,
    max_sh: Option<usize>,
    output: BuildLodOutput,
    splat_encoding: Option<SplatEncoding>,
    min_box: Option<[f32; 3]>,
    max_box: Option<[f32; 3]>,
    within_dist: Option<([f32; 3], f32)>,
    rebase_origin: Option<[f32; 3]>,
    skip_validate: bool,
    inflate: bool,
    cluster_sh: Option<usize>,
    cluster_sh_cpu: bool,
    cluster_sh_f16: Option<bool>,
    frontier_levels: Vec<FrontierLevel>,
    frontier_leaf_label: Option<String>,
    frontier_leaves_direct: bool,
    frontier_bounded: bool,
}

fn read_file_chunks(filename: &str, decoder: &mut impl ChunkReceiver) -> anyhow::Result<()> {
    const CHUNK_SIZE: usize = 1 * 1024 * 1024; // 1 MiB
    let mut reader = BufReader::new(File::open(filename).unwrap());
    let mut buffer = vec![0u8; CHUNK_SIZE];
    loop {
        let bytes_read = reader.read(&mut buffer).unwrap();
        if bytes_read == 0 {
            break;
        }
        decoder.push(&buffer[..bytes_read])?;
    }
    decoder.finish()
}

fn safe_frontier_label(label: &str) -> bool {
    !label.is_empty()
        && label
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
}

fn frontier_output_filename(base: &str, label: &str) -> String {
    let mut output = base.to_string();
    output.replace_range(output.rfind("-lod").unwrap().., &format!("-frontier-{}", label));
    output
}

fn feature_size_range<TS: TsplatArray>(splats: &TS, indices: &[usize]) -> Option<[f32; 2]> {
    indices.iter().fold(None, |range, &index| {
        let size = splats.get(index).feature_size();
        Some(match range {
            Some([min, max]) => [min.min(size), max.max(size)],
            None => [size, size],
        })
    })
}

fn page_content_bounds<TS: TsplatArray>(splats: &TS, chunk_size: usize) -> Vec<Option<[f32; 6]>> {
    (0..splats.len().div_ceil(chunk_size))
        .map(|chunk| {
            let start = chunk * chunk_size;
            let end = (start + chunk_size).min(splats.len());
            let mut bounds: Option<[f32; 6]> = None;
            for index in start..end {
                let splat = splats.get(index);
                let center = splat.center();
                // A sphere based on the largest principal scale is conservative
                // for any splat orientation and keeps page culling independent of it.
                // After opacity encoding, Spark expands support for LOD alpha.
                let d = if splat.opacity() > 1.0 {
                    (splat.opacity() * 4.0 - 3.0).min(5.0)
                } else { 1.0 };
                let radius = (3.0 + 0.7 * (d - 1.0)) * splat.max_scale();
                let next = [
                    center.x - radius,
                    center.y - radius,
                    center.z - radius,
                    center.x + radius,
                    center.y + radius,
                    center.z + radius,
                ];
                bounds = Some(match bounds {
                    Some(current) => [
                        current[0].min(next[0]),
                        current[1].min(next[1]),
                        current[2].min(next[2]),
                        current[3].max(next[3]),
                        current[4].max(next[4]),
                        current[5].max(next[5]),
                    ],
                    None => next,
                });
            }
            bounds
        })
        .collect()
}

fn sha256(bytes: &[u8]) -> String {
    format!("sha256:{:x}", Sha256::digest(bytes))
}

fn encode_output<TS: TsplatArray + SplatGetter>(
    mut splats: TS,
    output_filename: &str,
    options: &BuildLodOptions,
    mut description: serde_json::Map<String, serde_json::Value>,
    child_free: bool,
) {
    const PAGE_SPLATS: usize = 65536;

    let final_splat_count = splats.len();
    description.insert("final_splat_count".to_string(), final_splat_count.into());

    let num_sh = TsplatArray::max_sh_degree(&splats).min(options.max_sh.unwrap_or(3));
    let mut sh_clusters = None;
    if let Some(num_iterations) = options.cluster_sh {
        if num_sh > 0 {
            let num_clusters = splats.len().min(65536);
            let start_time = std::time::Instant::now();

            #[cfg(feature = "gpu")]
            if !options.cluster_sh_cpu {
                if let Ok(mut fnc) = GpuFindNearestClusters::new_with_f16(options.cluster_sh_f16) {
                    match sh_clustering::compute_sh_clusters(
                        &splats,
                        &mut fnc,
                        num_sh,
                        num_clusters,
                        num_iterations,
                        |s| println!("{}", s),
                    ) {
                        Ok(clusters) => sh_clusters = Some(clusters),
                        Err(error) => println!("Error in GPU SH clustering: {}", error),
                    }
                } else {
                    println!("GPU SH clustering unavailable");
                }
            }

            #[cfg(not(feature = "gpu"))]
            if !options.cluster_sh_cpu {
                println!("GPU SH clustering disabled at compile time");
            }

            if sh_clusters.is_none() {
                let mut fnc = sh_clustering::CpuFindNearestClusters::new();
                sh_clusters = Some(
                    sh_clustering::compute_sh_clusters(
                        &splats,
                        &mut fnc,
                        num_sh,
                        num_clusters,
                        num_iterations,
                        |s| println!("{}", s),
                    )
                    .unwrap(),
                );
            }

            description.insert(
                "sh_cluster_duration".to_string(),
                serde_json::Number::from_f64(start_time.elapsed().as_secs_f64()).into(),
            );
        }
    }

    splats.encode_lod_opacity();
    if options.inflate {
        for index in 0..splats.len() {
            let mut splat = splats.get_mut(index);
            if splat.opacity() > 1.0 {
                let d = splat.opacity() * 4.0 - 3.0;
                let opacity = ((d * d - 1.0) / std::f32::consts::E).exp();
                let rescale = opacity.powf(1.0 / 3.0);
                splat.set_scales(splat.scales() * rescale);
                splat.set_opacity(1.0);
            }
        }
        description.insert("inflate_scale".to_string(), true.into());
    }
    if child_free {
        description.insert("spark_lod_tree".to_string(), false.into());
    }

    match options.output {
        BuildLodOutput::Rad | BuildLodOutput::RadChunked => {
            let page_bounds = page_content_bounds(&splats, PAGE_SPLATS);
            let mut encoder = RadEncoder::new(splats);
            if child_free {
                encoder = encoder.with_lod_opacity(!options.inflate);
            }
            if let Some(sh_clusters) = sh_clusters {
                encoder = encoder.with_sh_clusters(sh_clusters);
            }

            description.insert(
                "input_encoding".to_string(),
                serde_json::json!({
                    "center": encoder.center_encoding,
                    "alpha": encoder.alpha_encoding,
                    "rgb": encoder.rgb_encoding,
                    "scales": encoder.scales_encoding,
                    "orientation": encoder.orientation_encoding,
                    "sh": encoder.sh_encoding,
                    "encoding": encoder.encoding,
                    "sh_label": encoder.sh_label_encoding,
                }),
            );
            encoder.resolve_encoding();
            description.insert(
                "resolved_encoding".to_string(),
                serde_json::json!({
                    "center": encoder.center_encoding,
                    "alpha": encoder.alpha_encoding,
                    "rgb": encoder.rgb_encoding,
                    "scales": encoder.scales_encoding,
                    "orientation": encoder.orientation_encoding,
                    "sh": encoder.sh_encoding,
                    "encoding": encoder.encoding,
                    "sh_label": encoder.sh_label_encoding,
                }),
            );

            println!("Encoding RAD file with center={:?}, alpha={:?}, rgb={:?}, scales={:?}, orientation={:?}, sh={:?}", encoder.center_encoding, encoder.alpha_encoding, encoder.rgb_encoding, encoder.scales_encoding, encoder.orientation_encoding, encoder.sh_encoding);
            let comment = serde_json::to_string_pretty(&description).unwrap();
            let mut encoder = encoder.with_comment(comment);
            let rad_path = format!("{}.rad", output_filename);
            let mut writer = BufWriter::new(File::create(&rad_path).unwrap());

            if options.output == BuildLodOutput::Rad {
                encoder.encode(&mut writer).unwrap();
                writer.flush().unwrap();
            } else {
                let mut output_path = std::path::PathBuf::from(output_filename);
                let filename_only = output_path.file_name().unwrap().to_str().unwrap();
                let chunk_prefix = format!("{}-", filename_only);
                let chunks = encoder.encode_with_chunks(&mut writer, &chunk_prefix).unwrap();
                writer.flush().unwrap();

                let mut pages = Vec::with_capacity(chunks.len());
                for (chunk_index, (filename, chunk)) in chunks.into_iter().enumerate() {
                    output_path.set_file_name(&filename);
                    let mut chunk_writer = BufWriter::new(File::create(&output_path).unwrap());
                    chunk_writer.write_all(&chunk).unwrap();
                    chunk_writer.flush().unwrap();
                    let start = chunk_index * PAGE_SPLATS;
                    let count = (final_splat_count - start).min(PAGE_SPLATS);
                    pages.push(serde_json::json!({
                        "chunk": chunk_index,
                        "uri": filename,
                        "splat_count": count,
                        "byte_size": chunk.len(),
                        "content_bbox": page_bounds[chunk_index],
                        "content_hash": sha256(&chunk),
                    }));
                    println!("Wrote {} ({} bytes)", output_path.display(), chunk.len());
                }

                let rad_name = std::path::Path::new(&rad_path)
                    .file_name()
                    .unwrap()
                    .to_str()
                    .unwrap();
                let manifest = serde_json::json!({
                    "schema_version": 1,
                    "rad_uri": rad_name,
                    "bounds_space": "payload_local",
                    "page_capacity": PAGE_SPLATS,
                    "page_count": pages.len(),
                    "splat_count": final_splat_count,
                    "rad_byte_size": fs::metadata(&rad_path).unwrap().len(),
                    "pages": pages,
                });
                let manifest_path = format!("{}.pages.json", output_filename);
                let mut manifest_writer = BufWriter::new(File::create(&manifest_path).unwrap());
                serde_json::to_writer_pretty(&mut manifest_writer, &manifest).unwrap();
                manifest_writer.write_all(b"\n").unwrap();
                manifest_writer.flush().unwrap();
                println!("Wrote {}", manifest_path);
            }
            println!("Wrote {}", rad_path);
        }
        BuildLodOutput::Spz => {
            let encoder = SpzEncoder::new(splats);
            let bytes = encoder.encode().unwrap();
            let filename_ext = format!("{}.spz", output_filename);
            let mut writer = BufWriter::new(File::create(&filename_ext).unwrap());
            writer.write_all(&bytes).unwrap();
            println!("Wrote {} ({} bytes)", filename_ext, bytes.len());
        }
        BuildLodOutput::SpzChunked => {
            let num_splats = splats.len();
            let num_chunks = num_splats.div_ceil(65536);
            for chunk in 0..num_chunks {
                let start = chunk * 65536;
                let count = (num_splats - start).min(65536);
                let subset = splats.clone_subset(start, count);
                let bytes = SpzEncoder::new(subset).encode().unwrap();
                let filename_ext = format!("{}-{}.spz", output_filename, chunk);
                let mut writer = BufWriter::new(File::create(&filename_ext).unwrap());
                writer.write_all(&bytes).unwrap();
                println!("Chunk {}: Wrote {} ({} bytes)", chunk, filename_ext, bytes.len());
            }
        }
    }
}

fn process_file_lod(filename: &str, options: &BuildLodOptions) {
    match options.tsplat {
        BuildLodTsplat::Gsplat => {
            let splats = GsplatArray::new();
            process_file_lod_tsplat(filename, options, splats)
        },
        BuildLodTsplat::Csplat => {
            let splats = CsplatArray::new_encoding(options.splat_encoding.clone());
            process_file_lod_tsplat(filename, options, splats)
        }
    }
}

fn process_file_lod_tsplat<TS: SplatReceiver + TsplatArray + SplatGetter>(filename: &str, options: &BuildLodOptions, splats: TS) {
    let mut decoder = MultiDecoder::new(splats, None, Some(&filename));
    let mut splats = match read_file_chunks(&filename, &mut decoder) {
        Ok(_) => {
            println!("Detected file type: {:?}", decoder.file_type.unwrap());
            decoder.into_splats()
        }
        Err(error) => {
            eprintln!("Decoding failed: {:?}", error);
            return;
        }
    };

    let mut description = serde_json::Map::new();

    let input_splat_count = splats.len();
    let input_sh_degree = TsplatArray::max_sh_degree(&splats);

    println!("Read: num_splats: {} with sh_degree: {}", input_splat_count, input_sh_degree);
    description.insert("input_splat_count".to_string(), serde_json::Value::Number(input_splat_count.into()));
    description.insert("input_sh_degree".to_string(), serde_json::Value::Number(input_sh_degree.into()));

    if !options.skip_validate {
        let mut invalid_count = 0;

        for index in 0..splats.len() {
            let splat = splats.get(index);
            if !splat.center().is_finite() || !splat.scales().is_finite() || !splat.quaternion().is_finite() ||
                !splat.opacity().is_finite() || !splat.rgb().is_finite() || !splat.quaternion().is_finite()
            {
                if invalid_count < 100 {
                    eprintln!("Splat {} not finite: {:?}", index, splat);
                }
                invalid_count += 1;
            }
        }
        if invalid_count > 0 {
            eprintln!("Found {} invalid splats", invalid_count);
            eprintln!("Stopping processing due to invalid splats! To continue, use --skip-validate");
            return;
        }
    }

    let mut zero_opacity = 0;
    let mut zero_scale = 0;
    let mut invalid_quat = 0;

    splats.retain(|splat| {
        zero_opacity += if splat.opacity() > 0.0 { 0 } else { 1 };
        zero_scale += if splat.max_scale() > 0.0 { 0 } else { 1 };
        invalid_quat += if splat.quaternion().is_finite() && splat.quaternion().length() > 0.0 { 0 } else { 1 };
        (splat.opacity() > 0.0) && (splat.max_scale() > 0.0) &&
        (splat.quaternion().is_finite() && splat.quaternion().length() > 0.0)
    });

    if input_splat_count != splats.len() {
        println!("zero_opacity: {}, zero_scale: {}, invalid_quat: {}", zero_opacity, zero_scale, invalid_quat);
        println!("Removed {} empty splats, remaining splats.len={}", input_splat_count - splats.len(), splats.len());
        description.insert("empty_splat_count".to_string(), serde_json::Value::Number((input_splat_count - splats.len()).into()));
        description.insert("initial_splat_count".to_string(), serde_json::Value::Number(splats.len().into()));
    }

    if let Some(max_sh) = options.max_sh {
        splats.clamp_sh_degree(max_sh);
        description.insert("clamp_sh_degree".to_string(), serde_json::Value::Number(max_sh.into()));
    }

    if let Some(min_box) = options.min_box {
        splats.retain(|splat| {
            splat.center().x >= min_box[0] && splat.center().y >= min_box[1] && splat.center().z >= min_box[2]
        });
        description.insert("min_box".to_string(), serde_json::Value::Array(min_box.iter().map(|&v| serde_json::Number::from_f64(v as f64).into()).collect()));
    }

    if let Some(max_box) = options.max_box {
        splats.retain(|splat| {
            splat.center().x <= max_box[0] && splat.center().y <= max_box[1] && splat.center().z <= max_box[2]
        });
        description.insert("max_box".to_string(), serde_json::Value::Array(max_box.iter().map(|&v| serde_json::Number::from_f64(v as f64).into()).collect()));
    }

    if let Some((origin, dist)) = options.within_dist {
        splats.retain(|splat| {
            let center = splat.center();
            let dist2 = (center.x - origin[0]).powi(2) + (center.y - origin[1]).powi(2) + (center.z - origin[2]).powi(2);
            dist2 <= dist * dist
        });
        description.insert("within_dist".to_string(), serde_json::Value::Array(origin.iter().map(|&v| serde_json::Number::from_f64(v as f64).into()).collect()));
        description.insert("within_dist_radius".to_string(), serde_json::Number::from_f64(dist as f64).into());
    }

    if let Some(origin) = options.rebase_origin {
        for index in 0..splats.len() {
            let mut splat = splats.get_mut(index);
            let mut center = splat.center();
            center.x -= origin[0];
            center.y -= origin[1];
            center.z -= origin[2];
            splat.set_center(center);
        }
        description.insert("rebase_origin".to_string(), serde_json::Value::Array(origin.iter().map(|&v| serde_json::Number::from_f64(v as f64).into()).collect()));
    }

    let mut output_filename = filename.to_string();
    if let Some(dot) = filename.rfind('.') {
        output_filename.replace_range(dot.., "-lod");
    } else {
        output_filename.push_str("-lod");
    }

    if options.unlod {
        println!("Un-LODing {}", filename);
        let orig_splats_len = splats.len();
        splats.retain_children(|_, children| children.is_empty());
        if orig_splats_len != splats.len() {
            println!("Removed {} splats with children", orig_splats_len - splats.len());
        } else {
            println!("Skipping {} because it doesn't have children", filename);
            return;
        }
        splats.clear_children();
        output_filename.replace_range(output_filename.rfind("-lod").unwrap().., "");
        description.insert("unlod".to_string(), serde_json::Value::Bool(true));
    }

    let method = match options.method.clone() {
        BuildLodMethod::Quick => BuildLodMethod::TinyLod { lod_base: 1.5 },
        BuildLodMethod::Quality => BuildLodMethod::BhattLod { lod_base: 1.75 },
        other => other,
    };
    description.insert("method".to_string(), serde_json::Value::String(format!("{:?}", method)));

    let start_time = std::time::Instant::now();

    let mut forest_roots = None;
    if options.frontier_bounded {
        let limit = options.frontier_levels.iter().map(|level| level.max_feature_size)
            .reduce(f32::max).expect("bounded aggregation requires coarse frontier levels");
        let BuildLodMethod::BhattLod { lod_base } = method else {
            panic!("bounded aggregation requires quality/bhatt-lod");
        };
        let roots = bhatt_lod::compute_lod_forest(&mut splats, lod_base, limit, |s| println!("{}", s));
        description.insert("bounded_aggregation".to_string(), true.into());
        description.insert("aggregation_feature_size_limit".to_string(), limit.into());
        description.insert("aggregation_root_count".to_string(), roots.len().into());
        forest_roots = Some(roots);
    } else if options.frontier_leaves_direct {
        // Leaf-only publication needs no aggregate ancestors. Keep the normal
        // validation, cropping, SH truncation, and encoding paths unchanged.
        assert!(!splats.has_children(), "--frontier-leaves-direct requires child-free source splats");
        println!("Skipping LoD aggregation for direct leaf export");
        description.insert("aggregation_skipped".to_string(), true.into());
    } else {
        match method {
            BuildLodMethod::TinyLod { lod_base } => {
                let merge_filter = false;
                tiny_lod::compute_lod_tree(&mut splats, lod_base, merge_filter, |s| println!("{}", s));
            },
            BuildLodMethod::BhattLod { lod_base } => {
                bhatt_lod::compute_lod_tree(&mut splats, lod_base, |s| println!("{}", s));
            },
            _ => unreachable!()
        }
    }

    let lod_duration = start_time.elapsed();
    description.insert("lod_duration".to_string(), serde_json::Number::from_f64(lod_duration.as_secs_f64()).into());

    let has_frontier_outputs =
        !options.frontier_levels.is_empty() || options.frontier_leaf_label.is_some();
    if has_frontier_outputs {
        let lod_tree_splat_count = splats.len();
        for level in &options.frontier_levels {
            let indices = match &forest_roots {
                Some(roots) => lod_frontier::feature_size_frontier_from_roots(&splats, roots, level.max_feature_size),
                None => lod_frontier::feature_size_frontier(&splats, level.max_feature_size),
            };
            let mut inflated_aggregates = 0usize;
            let mut oversized_leaves = 0usize;
            let mut maximum_export_size = 0.0f32;
            for &index in &indices {
                let splat = splats.get(index);
                let d = splat.lod_opacity().min(5.0);
                let inflation = if splat.opacity() > 1.0 {
                    ((d * d - 1.0) / (3.0 * std::f32::consts::E)).exp()
                } else { 1.0 };
                let exported_size = 2.0 * splat.max_scale() * inflation;
                maximum_export_size = maximum_export_size.max(exported_size);
                if exported_size > level.max_feature_size {
                    if splats.get_children(index).is_empty() {
                        oversized_leaves += 1;
                    } else {
                        inflated_aggregates += 1;
                    }
                }
            }
            println!("Frontier export diagnostics: inflated_aggregates_over_limit={} original_leaves_over_limit={} maximum_export_size={}",
                inflated_aggregates, oversized_leaves, maximum_export_size);
            let range = feature_size_range(&splats, &indices);
            let ordered = lod_frontier::spatially_order_indices(&splats, &indices);
            let mut output_splats = splats.new_from_index_map(&ordered);
            output_splats.clear_children();

            let mut level_description = description.clone();
            level_description.insert("frontier_label".to_string(), level.label.clone().into());
            level_description.insert(
                "frontier_feature_size".to_string(),
                serde_json::Number::from_f64(level.max_feature_size as f64).into(),
            );
            level_description.insert("lod_tree_splat_count".to_string(), lod_tree_splat_count.into());
            if let Some([min, max]) = range {
                level_description.insert(
                    "frontier_min_feature_size".to_string(),
                    serde_json::Number::from_f64(min as f64).into(),
                );
                level_description.insert(
                    "frontier_max_feature_size".to_string(),
                    serde_json::Number::from_f64(max as f64).into(),
                );
            }
            println!(
                "Selected {} splats from {} LoD-tree splats for frontier {} (maximum feature size {})",
                output_splats.len(), lod_tree_splat_count, level.label, level.max_feature_size,
            );
            encode_output(
                output_splats,
                &frontier_output_filename(&output_filename, &level.label),
                options,
                level_description,
                true,
            );
        }

        if let Some(label) = &options.frontier_leaf_label {
            let indices = lod_frontier::leaf_indices(&splats);
            let ordered = lod_frontier::spatially_order_indices(&splats, &indices);
            let mut output_splats = splats.new_from_index_map(&ordered);
            output_splats.clear_children();
            let mut leaf_description = description.clone();
            leaf_description.insert("frontier_label".to_string(), label.clone().into());
            leaf_description.insert("frontier_leaves".to_string(), true.into());
            leaf_description.insert("lod_tree_splat_count".to_string(), lod_tree_splat_count.into());
            println!(
                "Selected {} original leaves from {} LoD-tree splats for frontier {}",
                output_splats.len(), lod_tree_splat_count, label,
            );
            encode_output(
                output_splats,
                &frontier_output_filename(&output_filename, label),
                options,
                leaf_description,
                true,
            );
        }
        return;
    }

    let start_time = std::time::Instant::now();
    chunk_tree::chunk_tree(&mut splats, 0, |s| println!("{}", s));
    let chunk_duration = start_time.elapsed();
    description.insert("chunk_duration".to_string(), serde_json::Number::from_f64(chunk_duration.as_secs_f64()).into());

    let final_splat_count = splats.len();
    description.insert("final_splat_count".to_string(), serde_json::Value::Number(final_splat_count.into()));
    let num_sh = TsplatArray::max_sh_degree(&splats);
    description.insert("max_sh_degree".to_string(), serde_json::Value::Number(num_sh.into()));
    let mut sh_clusters = None;
    if let Some(num_iterations) = options.cluster_sh {
        if num_sh > 0 {
            let num_clusters = splats.len().min(65536);
            let start_time = std::time::Instant::now();

            #[cfg(feature = "gpu")]
            if !options.cluster_sh_cpu {
                if let Ok(mut fnc) = GpuFindNearestClusters::new_with_f16(options.cluster_sh_f16) {
                    match sh_clustering::compute_sh_clusters(
                        &splats,
                        &mut fnc,
                        num_sh,
                        num_clusters,
                        num_iterations,
                        |s| println!("{}", s),
                    ) {
                        Ok(clusters) => {
                            sh_clusters = Some(clusters);
                        },
                        Err(e) => {
                            println!("Error in GPU SH clustering: {}", e);
                        },
                    }
                } else {
                    println!("GPU SH clustering unavailable");
                }
            }

            #[cfg(not(feature = "gpu"))]
            if !options.cluster_sh_cpu {
                println!("GPU SH clustering disabled at compile time");
            }

            if sh_clusters.is_none() {
                let mut fnc = sh_clustering::CpuFindNearestClusters::new();
                let clusters = sh_clustering::compute_sh_clusters(
                    &splats,
                    &mut fnc,
                    num_sh,
                    num_clusters,
                    num_iterations,
                    |s| println!("{}", s),
                ).unwrap();
                sh_clusters = Some(clusters);
            }
            
            let sh_cluster_duration = start_time.elapsed();
            description.insert("sh_cluster_duration".to_string(), serde_json::Number::from_f64(sh_cluster_duration.as_secs_f64()).into());
        }
    }

    splats.encode_lod_opacity();

    if options.inflate {
        for i in 0..splats.len() {
            let mut splat = splats.get_mut(i);        
            if splat.opacity() > 1.0 {
                let d = splat.opacity() * 4.0 - 3.0;
                let opacity = ((d * d - 1.0) / std::f32::consts::E).exp();
                let rescale = opacity.powf(1.0 / 3.0);
                splat.set_scales(splat.scales() * rescale);
                splat.set_opacity(1.0);
            }
        }

        description.insert("inflate_scale".to_string(), serde_json::Value::Bool(true));
    }

    match options.output {
        BuildLodOutput::Rad | BuildLodOutput::RadChunked => {
            let mut encoder = RadEncoder::new(splats);
            if let Some(sh_clusters) = sh_clusters {
                encoder = encoder.with_sh_clusters(sh_clusters);
            }

            let input_encoding = serde_json::json!({
                "center": encoder.center_encoding,
                "alpha": encoder.alpha_encoding,
                "rgb": encoder.rgb_encoding,
                "scales": encoder.scales_encoding,
                "orientation": encoder.orientation_encoding,
                "sh": encoder.sh_encoding,
                "encoding": encoder.encoding,
                "sh_label": encoder.sh_label_encoding,
            });
            description.insert("input_encoding".to_string(), input_encoding);

            encoder.resolve_encoding();
            let resolved_encoding = serde_json::json!({
                "center": encoder.center_encoding,
                "alpha": encoder.alpha_encoding,
                "rgb": encoder.rgb_encoding,
                "scales": encoder.scales_encoding,
                "orientation": encoder.orientation_encoding,
                "sh": encoder.sh_encoding,
                "encoding": encoder.encoding,
                "sh_label": encoder.sh_label_encoding,
            });
            description.insert("resolved_encoding".to_string(), resolved_encoding);

            println!("Encoding RAD file with center={:?}, alpha={:?}, rgb={:?}, scales={:?}, orientation={:?}, sh={:?}", encoder.center_encoding, encoder.alpha_encoding, encoder.rgb_encoding, encoder.scales_encoding, encoder.orientation_encoding, encoder.sh_encoding);
            if let Some(encoding) = encoder.encoding.as_ref() {
                println!("Splat Encoding: {:?}", encoding);
            }

            let comment = serde_json::to_string_pretty(&description).unwrap();
            println!("Comment: {}", comment);
            let mut encoder = encoder.with_comment(comment);
            
            let filename_ext = format!("{}.rad", output_filename);
            let mut writer = BufWriter::new(File::create(&filename_ext).unwrap());

            if options.output == BuildLodOutput::Rad {
                encoder.encode(&mut writer).unwrap();
            } else {
                let mut output_path = std::path::PathBuf::from(&output_filename);
                let filename_only = output_path.file_name().unwrap().to_str().unwrap();
                let chunk_prefix = format!("{}-", filename_only);
                let chunks = encoder.encode_with_chunks(&mut writer, &chunk_prefix).unwrap();
                for (filename, chunk) in chunks {
                    output_path.set_file_name(&filename);
                    let mut chunk_writer = BufWriter::new(File::create(&output_path).unwrap());
                    chunk_writer.write_all(&chunk).unwrap();
                    println!("Wrote {} ({} bytes)", filename, chunk.len());
                }
            }
            println!("Wrote {}", filename_ext);
        },
        BuildLodOutput::Spz => {
            let encoder = SpzEncoder::new(splats);
            let bytes = encoder.encode().unwrap();
            let filename_ext = format!("{}.spz", output_filename);
            let mut writer = BufWriter::new(File::create(&filename_ext).unwrap());
            writer.write_all(&bytes).unwrap();
            println!("Wrote {} ({} bytes)", filename_ext, bytes.len());
        },
        BuildLodOutput::SpzChunked => {
            let num_splats = splats.len();
            let num_chunks = num_splats.div_ceil(65536);
            for chunk in 0..num_chunks {
                let start = chunk * 65536;
                let count = (num_splats - start).min(65536);
                
                let subset = splats.clone_subset(start, count);
                let encoder = SpzEncoder::new(subset);
                let bytes = encoder.encode().unwrap();
                let filename_ext = format!("{}-{}.spz", output_filename, chunk);
                let mut writer = BufWriter::new(File::create(&filename_ext).unwrap());
                writer.write_all(&bytes).unwrap();
                println!("Chunk {}: Wrote {} ({} bytes)", chunk, filename_ext, bytes.len());
            }
        },
    }
}

#[cfg(test)]
mod direct_leaf_tests {
    use super::*;
    use spark_lib::gsplat::Gsplat;

    fn records(path: &str) -> Vec<Vec<u32>> {
        let mut decoder = MultiDecoder::new(GsplatArray::new_capacity(0, 0), None, Some(path));
        read_file_chunks(path, &mut decoder).unwrap();
        let splats = decoder.into_splats();
        let mut records: Vec<_> = splats.splats.iter().map(|splat| {
            let mut record: Vec<_> = splat.center.to_array().map(f32::to_bits).into();
            record.push(splat.opacity.to_bits() as u32);
            record.extend(splat.rgb.map(|v| v.to_bits() as u32));
            record.extend(splat.ln_scales.map(|v| v.to_bits() as u32));
            record.extend(splat.quaternion.map(|v| v.to_bits() as u32));
            record
        }).collect();
        records.sort();
        records
    }

    #[test]
    fn direct_leaves_match_full_tree_after_rad_roundtrip() {
        let directory = std::env::temp_dir().join(format!("spark-direct-leaves-{}", std::process::id()));
        fs::create_dir_all(&directory).unwrap();
        for count in [1, 32] {
            let mut splats = GsplatArray::new_capacity(count, 0);
            for index in 0..count {
                let mut splat = Gsplat::default();
                let mut view = &mut splat;
                view.set_center([(index / 2) as f32, 0.0, 0.0].into());
                view.set_opacity(0.7);
                view.set_rgb([0.2, 0.4, 0.6].into());
                // Include collocated leaves, a zero normal axis, and a large leaf.
                view.set_scales([if index == 0 { 20.0 } else { 0.3 }, 0.2, 0.0].into());
                view.set_quaternion(Default::default());
                splats.push_splat(splat, None, None, None);
            }
            let source = directory.join("source.rad");
            RadEncoder::new(splats).encode(&mut File::create(&source).unwrap()).unwrap();
            let filename = source.to_str().unwrap();
            let options = BuildLodOptions {
                frontier_leaf_label: Some("reference".into()),
                max_sh: Some(0),
                ..Default::default()
            };
            process_file_lod(filename, &options);
            process_file_lod(filename, &BuildLodOptions {
                frontier_leaf_label: Some("direct".into()),
                frontier_leaves_direct: true,
                ..options
            });
            let reference = records(directory.join("source-frontier-reference.rad").to_str().unwrap());
            let direct = records(directory.join("source-frontier-direct.rad").to_str().unwrap());
            assert_eq!(direct.len(), count);
            assert_eq!(direct, reference);
        }
        fs::remove_dir_all(directory).unwrap();
    }
}

fn show_usage_exit() {
    eprintln!("Usage: build-lod");
    eprintln!("  [--unlod]                                       // Remove LoD nodes with children from file");
    eprintln!("  [--csplat] [--gsplat]                           // Use compact (csplat) or higher-precision (default gsplat) splat encoding");
    eprintln!("  [--quick] [--quality]                           // Use quick (tiny-lod) or quality (bhatt-lod) LoD method (default quality)");
    eprintln!("  [--tiny-lod[=<base>]] [--bhatt-lod[=<base>]]    // Use tiny-lod (default base 1.5) or bhatt-lod (default base 1.75) LoD method");
    eprintln!("  [--max-sh=<max-sh>]                             // Set maximum SH degree (default 3)");
    eprintln!("  [--frontier-feature-size=<size>]                // Export one child-free LoD cut (compatibility shorthand)");
    eprintln!("  [--frontier-level=<label>:<size>]               // Export a named child-free cut; may be repeated");
    eprintln!("  [--frontier-leaves=<label>]                     // Export original leaves as a named child-free level");
    eprintln!("  [--frontier-leaves-direct]                      // Experimental: bypass aggregation for leaf-only export");
    eprintln!("  [--frontier-bounded]                            // Experimental: quality forest bounded by coarsest requested frontier");
    eprintln!("  [--rad] [--rad-chunked] [--spz] [--spz-chunked] // Output RAD (+chunked) or SPZ (+chunked) output files");
    eprintln!("  [--min-box=<x>,<y>,<z>]                         // Crop input file to minimum bounding coord");
    eprintln!("  [--max-box=<x>,<y>,<z>]                         // Crop input file to maximum bounding coord");
    eprintln!("  [--within-dist=<x>,<y>,<z>,<radius>]            // Crop input file to within radius of a point");
    eprintln!("  [--rebase-origin=<x>,<y>,<z>]                   // Subtract a world-space origin before building LoD");
    eprintln!("  [--skip-validate]                               // Skip validation of input file");
    eprintln!("  [--inflate]                                     // Inflate scales to output normal splat opacity 0..1");
    eprintln!("  [--cluster-sh[=<iterations>]]                   // Cluster SH coefficients into <=64K codebook (default 10 iterations)");
    eprintln!("  [--cluster-sh-cpu[=<iterations>]]               // Cluster SH coefficients using CPU");
    eprintln!("  [--cluster-sh-f16[=auto,true,false]]            // Force GPU SH coefficients to use float16 (default if available)");
    eprintln!("  <file.ply|file.spz|file.compressed.ply|file.splat|file.ksplat|file.sog|file.rad> [...] // Multiple input files and wildcards allowed");
    std::process::exit(1);
}

fn main() {
    let aggregation_args: Vec<String> = std::env::args().skip(1).collect();
    if aggregation_args.iter().any(|arg| arg == "--aggregation-tile") {
        if let Err(error) = aggregation_tile::run(&aggregation_args) {
            eprintln!("Aggregation failed: {error:#}");
            std::process::exit(1);
        }
        return;
    }
    let args: Vec<String> = std::env::args().skip(1).collect();

    let mut options = BuildLodOptions::default();
    let mut filenames = Vec::new();

    for arg in args {
        if arg == "--unlod" {
            options.unlod = true;
            println!("Using --unlod: Un-LoD file by removing nodes with children");
            continue;
        }
        if arg == "--csplat" {
            options.tsplat = BuildLodTsplat::Csplat;
            println!("Using --csplat: Compact splat encoding");
            continue;
        }
        if arg == "--gsplat" {
            options.tsplat = BuildLodTsplat::Gsplat;
            println!("Using --gsplat: Higher-precision splat encoding");
            continue;
        }
        if arg == "--quick" {
            options.method = BuildLodMethod::Quick;
            println!("Using --quick: Quick LoD method (tiny-lod base 1.5");
            continue;
        }
        if arg == "--quality" {
            options.method = BuildLodMethod::Quality;
            println!("Using --quality: Quality LoD method (bhatt-lod base 1.75)");
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--tiny-lod") {
            if let Some(rest) = rest.strip_prefix("=") {
                match rest.parse::<f32>() {
                    Ok(base) => {
                        let base = base.clamp(1.1, 16.0);
                        println!("Using --tiny-lod with base {}", base);
                        options.method = BuildLodMethod::TinyLod { lod_base: base };
                    }
                    Err(_) => {
                        eprintln!("Invalid --tiny-lod base: {}", rest);
                        show_usage_exit();
                    }
                }
            } else {
                options.method = BuildLodMethod::TinyLod { lod_base: 1.5 };
                println!("Using --tiny-lod with default base 1.5");
            }
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--bhatt-lod") {
            if let Some(rest) = rest.strip_prefix("=") {
                match rest.parse::<f32>() {
                    Ok(base) => {
                        let base = base.clamp(1.1, 16.0);
                        println!("Using --bhatt-lod with base {}", base);
                        options.method = BuildLodMethod::BhattLod { lod_base: base };
                    }
                    Err(_) => {
                        eprintln!("Invalid --bhatt-lod base: {}", rest);
                        show_usage_exit();
                    }
                }
            } else {
                options.method = BuildLodMethod::BhattLod { lod_base: 1.75 };
                println!("Using --bhatt-lod with default base 1.75");
            }
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--max-sh=") {
            match rest.parse::<usize>() {
                Ok(v) => {
                    println!("Using --max-sh={}", v.min(3));
                    options.max_sh = Some(v.min(3));
                }
                Err(_) => {
                    eprintln!("Invalid --max-sh value: {}", rest);
                    show_usage_exit();
                }
            }
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--frontier-feature-size=") {
            match rest.parse::<f32>() {
                Ok(v) if v.is_finite() && v > 0.0 => {
                    println!("Using --frontier-feature-size={}", v);
                    options.frontier_levels.push(FrontierLevel {
                        label: rest.to_string(),
                        max_feature_size: v,
                    });
                }
                _ => {
                    eprintln!("Invalid --frontier-feature-size value: {}", rest);
                    show_usage_exit();
                }
            }
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--frontier-level=") {
            let parsed = rest
                .split_once(':')
                .and_then(|(label, value)| value.parse::<f32>().ok().map(|size| (label, size)));
            match parsed {
                Some((label, size))
                    if safe_frontier_label(label) && size.is_finite() && size > 0.0 =>
                {
                    println!("Using --frontier-level={}:{}", label, size);
                    options.frontier_levels.push(FrontierLevel {
                        label: label.to_string(),
                        max_feature_size: size,
                    });
                }
                _ => {
                    eprintln!("Invalid --frontier-level value: {}", rest);
                    show_usage_exit();
                }
            }
            continue;
        }
        if arg == "--frontier-bounded" {
            options.frontier_bounded = true;
            continue;
        }
        if arg == "--frontier-leaves-direct" {
            options.frontier_leaves_direct = true;
            continue;
        }
        if let Some(label) = arg.strip_prefix("--frontier-leaves=") {
            if !safe_frontier_label(label) {
                eprintln!("Invalid --frontier-leaves label: {}", label);
                show_usage_exit();
            }
            println!("Using --frontier-leaves={}", label);
            options.frontier_leaf_label = Some(label.to_string());
            continue;
        }
        if arg == "--rad" {
            options.output = BuildLodOutput::Rad;
            println!("Using --rad: RAD file output (default)");
            continue;
        }
        if arg == "--rad-chunked" {
            options.output = BuildLodOutput::RadChunked;
            println!("Using --rad-chunked: Chunk RAD file output");
            continue;
        }
        if arg == "--spz" {
            options.output = BuildLodOutput::Spz;
            println!("Using --spz: SPZ file output");
            continue;
        }
        if arg == "--spz-chunked" {
            options.output = BuildLodOutput::SpzChunked;
            println!("Using --spz-chunked: Chunk SPZ file output");
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--min-box=") {
            let values = rest.split(",").map(|v| v.parse::<f32>().unwrap()).collect::<Vec<f32>>();
            if values.len() != 3 {
                eprintln!("Invalid --min-box value: {}", rest);
                show_usage_exit();
            }
            options.min_box = Some([values[0], values[1], values[2]]);
            println!("Using --min-box={:?}", options.min_box);
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--max-box=") {
            let values = rest.split(",").map(|v| v.parse::<f32>().unwrap()).collect::<Vec<f32>>();
            if values.len() != 3 {
                eprintln!("Invalid --max-box value: {}", rest);
                show_usage_exit();
            }
            options.max_box = Some([values[0], values[1], values[2]]);
            println!("Using --max-box={:?}", options.max_box);
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--within-dist=") {
            let values = rest.split(",").map(|v| v.parse::<f32>().unwrap()).collect::<Vec<f32>>();
            if values.len() != 4 {
                eprintln!("Invalid --within-dist value: {}", rest);
                show_usage_exit();
            }
            options.within_dist = Some(([values[0], values[1], values[2]], values[3]));
            println!("Using --within-dist={:?}", options.within_dist);
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--rebase-origin=") {
            let values = rest.split(",").map(|v| v.parse::<f32>()).collect::<Result<Vec<_>, _>>();
            match values {
                Ok(values) if values.len() == 3 && values.iter().all(|v| v.is_finite()) => {
                    options.rebase_origin = Some([values[0], values[1], values[2]]);
                    println!("Using --rebase-origin={:?}", options.rebase_origin);
                }
                _ => {
                    eprintln!("Invalid --rebase-origin value: {}", rest);
                    show_usage_exit();
                }
            }
            continue;
        }
        if arg == "--skip-validate" {
            options.skip_validate = true;
            println!("Using --skip-validate: Skip validation of input file");
            continue;
        }
        if arg == "--inflate" {
            options.inflate = true;
            println!("Using --inflate: Inflate scales to output normal splat opacity 0..1");
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--cluster-sh-cpu") {
            options.cluster_sh_cpu = true;
            if let Some(rest) = rest.strip_prefix("=") {
                match rest.parse::<usize>() {
                    Ok(v) => {
                        options.cluster_sh = Some(v);
                        println!("Using --cluster-sh-cpu with {} iterations", v);
                    }
                    Err(_) => {
                        eprintln!("Invalid --cluster-sh-cpu iterations: {}", rest);
                        show_usage_exit();
                    }
                }
            } else {
                options.cluster_sh = Some(10);
                println!("Using --cluster-sh-cpu with default 10 iterations");
            }
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--cluster-sh-f16") {
            if let Some(rest) = rest.strip_prefix("=") {
                match rest {
                    "auto" => { options.cluster_sh_f16 = None; },
                    "true" => { options.cluster_sh_f16 = Some(true); },
                    "false" => { options.cluster_sh_f16 = Some(false); },
                    _ => {
                        eprintln!("Invalid --cluster-sh-f16 value: {}", rest);
                        show_usage_exit();
                    }
                }
            }
            println!("Using --cluster-sh-f16={}", match options.cluster_sh_f16 {
                Some(true) => "true",
                Some(false) => "false",
                None => "auto",
            });
        }
        if let Some(rest) = arg.strip_prefix("--cluster-sh") {
            if let Some(rest) = rest.strip_prefix("=") {
                match rest.parse::<usize>() {
                    Ok(v) => {
                        options.cluster_sh = Some(v);
                        println!("Using --cluster-sh with {} iterations", v);
                    }
                    Err(_) => {
                        eprintln!("Invalid --cluster-sh iterations: {}", rest);
                        show_usage_exit();
                    }
                }
            } else {
                options.cluster_sh = Some(10);
                println!("Using --cluster-sh with default 10 iterations");
            }
            continue;
        }
        if arg.starts_with("--") {
            eprintln!("Unknown option: {}", arg);
            show_usage_exit();
        }
        filenames.push(arg);
    }

    if options.cluster_sh.is_some() && !options.output.is_rad() {
        eprintln!("--cluster-sh is only supported for RAD output");
        show_usage_exit();
    }

    let has_frontier_outputs =
        !options.frontier_levels.is_empty() || options.frontier_leaf_label.is_some();
    if options.frontier_bounded && (options.frontier_levels.is_empty()
        || options.frontier_leaves_direct
        || !matches!(options.method, BuildLodMethod::Quality | BuildLodMethod::BhattLod { .. }))
    {
        eprintln!("--frontier-bounded requires quality/bhatt-lod and coarse frontier levels; cannot use direct leaves mode");
        show_usage_exit();
    }
    if options.frontier_leaves_direct
        && (options.frontier_leaf_label.is_none() || !options.frontier_levels.is_empty())
    {
        eprintln!("--frontier-leaves-direct requires --frontier-leaves and no coarse frontier levels");
        show_usage_exit();
    }
    if options.unlod && has_frontier_outputs {
        eprintln!("--unlod cannot be combined with frontier exports");
        show_usage_exit();
    }

    if has_frontier_outputs && !options.output.is_rad() {
        eprintln!("frontier exports require --rad or --rad-chunked output");
        show_usage_exit();
    }

    let mut frontier_labels = std::collections::HashSet::new();
    for level in &options.frontier_levels {
        if !frontier_labels.insert(level.label.as_str()) {
            eprintln!("Duplicate frontier label: {}", level.label);
            show_usage_exit();
        }
    }
    if let Some(label) = options.frontier_leaf_label.as_deref() {
        if !frontier_labels.insert(label) {
            eprintln!("Duplicate frontier label: {}", label);
            show_usage_exit();
        }
    }

    if filenames.is_empty() {
        show_usage_exit();
    }

    for filename in filenames {
        println!("*** Processing: {}", filename);

        if filename.ends_with("-lod.spz") || filename.ends_with("-lod.rad") {
            if !options.unlod {
                println!("Skipping {} because it ends in -lod.*", filename);
                continue;
            }
        } else {
            if options.unlod {
                println!("Skipping {} because it doesn't end in -lod.*", filename);
                continue;
            }
        }

        process_file_lod(&filename, &options);
    }
}
