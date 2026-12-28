//! SH0 build intermediates, before opacity encoding or render-scale inflation.
use super::*;
use spark_lib::gsplat::Gsplat;
use half::f16;

const MAGIC: &[u8; 8] = b"GSAGG001";

fn read_base(mut file: impl Read, splats: &mut GsplatArray) -> anyhow::Result<()> {
    let mut header = [0u8; 16];
    file.read_exact(&mut header)?;
    anyhow::ensure!(&header[..8] == b"GSBASE01", "Invalid base source schema");
    let count = u64::from_le_bytes(header[8..].try_into()?);
    for _ in 0..count {
        let mut bytes = [0u8; 56];
        file.read_exact(&mut bytes)?;
        let v: [f32; 14] = std::array::from_fn(|i| f32::from_le_bytes(bytes[i*4..i*4+4].try_into().unwrap()));
        // Match the standard PLY decoder, including WXYZ -> XYZW and exp/log
        // scale conversion before Gsplat's float16 packing.
        let quat = [v[11], v[12], v[13], v[10]];
        let magnitude = quat.map(|x| x.powi(2)).iter().sum::<f32>().sqrt();
        splats.splats.push(Gsplat::new(
            glam::Vec3A::from_slice(&v[..3]), 1.0 / (1.0 + (-v[6]).exp()),
            glam::Vec3A::from_array(std::array::from_fn(|i| 0.5 + v[3+i] * spark_lib::ply::SH_C0)),
            glam::Vec3A::from_array([v[7].exp(), v[8].exp(), v[9].exp()]),
            glam::Quat::from_array(quat.map(|x| x / magnitude)),
        ));
    }
    let mut trailing = [0u8; 1];
    anyhow::ensure!(file.read(&mut trailing)? == 0, "Trailing base source bytes");
    splats.remove_invalid();
    Ok(())
}

fn read(path: &str, origin: [f64; 3], splats: &mut GsplatArray) -> anyhow::Result<()> {
    let mut file = BufReader::new(File::open(path)?);
    let mut magic = [0; 8];
    file.read_exact(&mut magic)?;
    anyhow::ensure!(&magic == MAGIC, "Invalid aggregation schema");
    file.read_exact(&mut magic)?;
    let count = u64::from_le_bytes(magic);
    anyhow::ensure!(fs::metadata(path)?.len() == 16 + count.checked_mul(68).ok_or_else(|| anyhow::anyhow!("size overflow"))?, "Invalid aggregation length");
    for _ in 0..count {
        let mut center = [0f32; 3];
        for d in 0..3 {
            file.read_exact(&mut magic)?;
            center[d] = (f64::from_le_bytes(magic) - origin[d]) as f32;
        }
        let mut values = [0f32; 11];
        for value in &mut values {
            let mut bytes = [0; 4];
            file.read_exact(&mut bytes)?;
            *value = f32::from_le_bytes(bytes);
        }
        anyhow::ensure!(center.iter().all(|x| x.is_finite()) && values.iter().enumerate().all(|(i, x)| x.is_finite() || ((4..7).contains(&i) && *x == f32::NEG_INFINITY)), "Non-finite intermediate");
        anyhow::ensure!(values[0] > 0.0 && values[7..].iter().any(|x| *x != 0.0), "Invalid intermediate Gaussian");
        // Store log scales directly: no exp/log, normalization, or opacity clamping.
        splats.splats.push(Gsplat {
            center: center.into(),
            opacity: f16::from_f32(values[0]),
            rgb: [values[1], values[2], values[3]].map(f16::from_f32),
            ln_scales: [values[4], values[5], values[6]].map(f16::from_f32),
            quaternion: [values[7], values[8], values[9], values[10]].map(f16::from_f32),
        });
    }
    Ok(())
}

fn write(path: &str, origin: [f64; 3], splats: &GsplatArray) -> anyhow::Result<()> {
    let mut file = BufWriter::new(File::create(path)?);
    file.write_all(MAGIC)?;
    file.write_all(&(splats.splats.len() as u64).to_le_bytes())?;
    for splat in &splats.splats {
        for (d, value) in splat.center.to_array().iter().enumerate() {
            file.write_all(&(*value as f64 + origin[d]).to_le_bytes())?;
        }
        for value in std::iter::once(splat.opacity).chain(splat.rgb).chain(splat.ln_scales).chain(splat.quaternion) {
            file.write_all(&value.to_f32().to_le_bytes())?;
        }
    }
    file.flush()?;
    Ok(())
}

pub fn run(args: &[String]) -> anyhow::Result<()> {
    let mut inputs = Vec::new();
    let mut source = None;
    let mut base_stdin = false;
    let mut output = None;
    let mut encode = None;
    let mut origin = None;
    let mut threshold = None;
    let mut construction_limit = None;
    let mut page_order = "morton";
    let mut lod_opacity = false;
    for arg in args {
        if arg == "--aggregation-tile" { continue; }
        if arg == "--base-stdin" { base_stdin = true; continue; }
        if arg == "--lod-opacity" { lod_opacity = true; continue; }
        if let Some(value) = arg.strip_prefix("--page-order=") {
            anyhow::ensure!(matches!(value, "morton" | "spatial-xy"), "Invalid page order: {}", value);
            page_order = value;
            continue;
        }
        if let Some(value) = arg.strip_prefix("--input=") { inputs.push(value); }
        else if let Some(value) = arg.strip_prefix("--source=") { source = Some(value); }
        else if let Some(value) = arg.strip_prefix("--output=") { output = Some(value); }
        else if let Some(value) = arg.strip_prefix("--encode=") { encode = Some(value); }
        else if let Some(value) = arg.strip_prefix("--origin=") {
            let xyz = value.split(',').map(str::parse::<f64>).collect::<Result<Vec<_>, _>>()?;
            anyhow::ensure!(xyz.len() == 3 && xyz.iter().all(|x| x.is_finite()), "Invalid origin");
            origin = Some([xyz[0], xyz[1], xyz[2]]);
        } else if let Some(value) = arg.strip_prefix("--threshold=") { threshold = Some(value.parse::<f32>()?); }
        else if let Some(value) = arg.strip_prefix("--construction-limit=") { construction_limit = Some(value.parse::<f32>()?); }
        else { anyhow::bail!("Unknown aggregation argument: {}", arg); }
    }
    let origin = origin.ok_or_else(|| anyhow::anyhow!("--origin required"))?;
    anyhow::ensure!(!lod_opacity || encode.is_some(), "--lod-opacity requires --encode");
    anyhow::ensure!(page_order == "morton" || encode.is_some(), "--page-order=spatial-xy requires --encode");
    anyhow::ensure!((usize::from(!inputs.is_empty()) + usize::from(source.is_some()) + usize::from(base_stdin) == 1)
        && (output.is_some() ^ encode.is_some()), "Supply inputs or rebased source and exactly one output/encode");
    if let Some(limit) = construction_limit {
        anyhow::ensure!(output.is_some() && limit.is_finite() && limit > 0.0
            && threshold.is_some_and(|t| t.is_finite() && t > 0.0 && limit >= t),
            "--construction-limit requires aggregation output and a positive threshold <= limit");
    }
    let mut splats = GsplatArray::new();
    if base_stdin { read_base(BufReader::new(std::io::stdin().lock()), &mut splats)?; }
    if let Some(source) = source {
        let mut decoder = MultiDecoder::new(splats, None, Some(source));
        read_file_chunks(source, &mut decoder)?;
        splats = decoder.into_splats();
        splats.clamp_sh_degree(0);
        splats.remove_invalid();
    }
    for input in inputs { read(input, origin, &mut splats)?; }
    if let Some(output) = output {
        let threshold = threshold.ok_or_else(|| anyhow::anyhow!("--threshold required (0 for leaves)"))?;
        anyhow::ensure!(threshold.is_finite() && threshold >= 0.0, "Invalid threshold");
        if threshold > 0.0 && !splats.splats.is_empty() {
            let roots = if let Some(limit) = construction_limit {
                bhatt_lod::compute_lod_forest_later_stop(&mut splats, 1.75, limit, |s| println!("{}", s))
            } else {
                bhatt_lod::compute_lod_forest(&mut splats, 1.75, threshold, |s| println!("{}", s))
            };
            let indices = lod_frontier::feature_size_frontier_from_roots(&splats, &roots, threshold);
            splats = splats.new_from_index_map(&indices);
            splats.clear_children();
        }
        write(output, origin, &splats)?;
    } else if !splats.splats.is_empty() {
        let indices: Vec<_> = (0..splats.splats.len()).collect();
        let ordered = if page_order == "spatial-xy" {
            lod_frontier::spatially_partitioned_indices(&splats, &indices, 65536, 2)
        } else {
            lod_frontier::spatially_order_indices(&splats, &indices)
        };
        splats = splats.new_from_index_map(&ordered);
        let options = BuildLodOptions { output: BuildLodOutput::RadChunked, max_sh: Some(0), inflate: !lod_opacity, ..Default::default() };
        let mut description = serde_json::Map::new();
        if page_order != "morton" { description.insert("page_order".into(), page_order.into()); }
        encode_output(splats, encode.unwrap(), &options, description, true);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn encode_options_are_validated_before_io() {
        let args = ["--origin=0,0,0", "--lod-opacity", "--output=unused"].map(str::to_string);
        assert!(run(&args).unwrap_err().to_string().contains("requires --encode"));
        let args = ["--page-order=unknown"].map(str::to_string);
        assert!(run(&args).unwrap_err().to_string().contains("Invalid page order"));
        let args = ["--origin=0,0,0", "--page-order=spatial-xy", "--output=unused"].map(str::to_string);
        assert!(run(&args).unwrap_err().to_string().contains("requires --encode"));
    }

    #[test]
    fn spatial_xy_direct_export_preserves_decoded_attributes_and_local_centers() {
        let dir = std::env::temp_dir().join(format!("spark-page-order-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let input = dir.join("input.agg");
        let origin = [600000.0, 4800000.0, 0.0];
        let mut splats = GsplatArray::new();
        for i in 0..65537 {
            splats.splats.push(Gsplat {
                center: [((i * 17) % 257) as f32 * 0.125, (i / 257) as f32 * 0.125, (i % 13) as f32].into(),
                opacity: f16::from_f32(0.7), rgb: [f16::from_f32((i % 255) as f32 / 255.0); 3],
                ln_scales: [-2.0, -3.0, -4.0].map(f16::from_f32),
                quaternion: [0.0, 0.0, 0.0, 1.0].map(f16::from_f32),
            });
        }
        write(input.to_str().unwrap(), origin, &splats).unwrap();
        let mut outputs = Vec::new();
        for mode in ["morton", "spatial-xy"] {
            let output = dir.join(mode);
            run(&["--aggregation-tile".to_owned(), "--origin=600000,4800000,0".to_owned(),
                format!("--input={}", input.display()), format!("--encode={}", output.display()),
                format!("--page-order={mode}")]).unwrap();
            let manifest: serde_json::Value = serde_json::from_slice(&fs::read(output.with_extension("pages.json")).unwrap()).unwrap();
            let pages = manifest["pages"].as_array().unwrap(); assert_eq!(pages.len(), 2);
            let mut records = Vec::new();
            for page in pages {
                let path = dir.join(page["uri"].as_str().unwrap());
                let mut decoder = MultiDecoder::new(GsplatArray::new(), None, path.to_str());
                read_file_chunks(path.to_str().unwrap(), &mut decoder).unwrap();
                let decoded = decoder.into_splats();
                for s in decoded.splats {
                    let mut record: Vec<u32> = s.center.to_array().map(f32::to_bits).into();
                    record.extend(std::iter::once(s.opacity).chain(s.rgb).chain(s.ln_scales).chain(s.quaternion).map(|v| v.to_bits() as u32));
                    records.push(record);
                }
            }
            records.sort(); outputs.push(records);
        }
        assert_eq!(outputs[0], outputs[1]);
        let mut expected: Vec<_> = splats.splats.iter().map(|s| s.center.to_array().map(f32::to_bits)).collect();
        let mut actual: Vec<[u32;3]> = outputs[1].iter().map(|r| r[..3].try_into().unwrap()).collect();
        expected.sort(); actual.sort(); assert_eq!(expected, actual);
        fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn linear_ply_preserves_excess_mass() {
        let mut ply = String::from("ply\nformat binary_little_endian 1.0\nelement vertex 1\n");
        for name in ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity_linear",
                     "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"] {
            ply += &format!("property float {name}\n");
        }
        ply += "end_header\n";
        let mut record = [0.0f32; 14];
        record[6] = 1.5;
        record[10] = 1.0;
        let mut decoder = MultiDecoder::new(GsplatArray::new(), None, Some("linear.ply"));
        decoder.push(ply.as_bytes()).unwrap();
        decoder.push(&record.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>()).unwrap();
        decoder.finish().unwrap();
        assert_eq!(decoder.into_splats().splats[0].opacity.to_f32(), 1.5);
    }

    #[test]
    fn binary_source_matches_ply_packing_and_filtering() {
        let mut records = Vec::new();
        for i in 0..128 {
            let mut v = [0.0f32; 14];
            v[..3].copy_from_slice(&[i as f32 * 0.013, -12.125, 0.00001]);
            v[3..6].copy_from_slice(&[-0.73, 1.2, 0.3333]);
            v[6] = i as f32 - 64.0;
            v[7..10].copy_from_slice(&[-2.1234, -5.6789, if i % 2 == 0 { -100.0 } else { -3.5 }]);
            v[10..14].copy_from_slice(&[0.1, 0.2, 0.3, 0.4]);
            if i == 5 { v[10..14].fill(0.0); }
            records.push(v);
        }
        let mut bytes = b"GSBASE01".to_vec();
        bytes.extend((records.len() as u64).to_le_bytes());
        let properties = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
            "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"];
        let mut ply = format!("ply\nformat binary_little_endian 1.0\nelement vertex {}\n", records.len());
        for name in properties { ply += &format!("property float {name}\n"); }
        ply += "end_header\n";
        let mut decoder = MultiDecoder::new(GsplatArray::new(), None, Some("test.ply"));
        decoder.push(ply.as_bytes()).unwrap();
        for record in records {
            let encoded: Vec<_> = record.iter().flat_map(|v| v.to_le_bytes()).collect();
            bytes.extend(&encoded);
            decoder.push(&encoded).unwrap();
        }
        decoder.finish().unwrap();
        let mut expected = decoder.into_splats();
        expected.clamp_sh_degree(0);
        expected.remove_invalid();
        let mut actual = GsplatArray::new();
        read_base(bytes.as_slice(), &mut actual).unwrap();
        assert_eq!(actual.len(), expected.len());
        for (a, b) in actual.splats.iter().zip(&expected.splats) {
            assert_eq!(a.center, b.center);
            assert_eq!(a.opacity, b.opacity);
            assert_eq!(a.rgb, b.rgb);
            assert_eq!(a.ln_scales, b.ln_scales);
            assert_eq!(a.quaternion, b.quaternion);
        }
        bytes.pop();
        assert!(read_base(bytes.as_slice(), &mut GsplatArray::new()).is_err());
        assert!(read_base(b"GSBASE01\0\0\0\0\0\0\0\0extra".as_slice(), &mut GsplatArray::new()).is_err());
        assert!(read_base(b"GSBASE01\0\0\0\0\0\0\0\0".as_slice(), &mut GsplatArray::new()).is_ok());
    }

    #[test]
    fn rejects_invalid_later_stop_options_before_loading_input() {
        for (threshold, limit, destination) in [
            ("4", "2", "--output=unused"),
            ("0", "8", "--output=unused"),
            ("4", "NaN", "--output=unused"),
            ("4", "inf", "--output=unused"),
            ("4", "8", "--encode=unused"),
        ] {
            let args = vec!["--aggregation-tile".to_owned(), "--origin=0,0,0".to_owned(),
                "--input=missing".to_owned(), destination.to_owned(),
                format!("--threshold={threshold}"), format!("--construction-limit={limit}")];
            let error = run(&args).unwrap_err().to_string();
            assert!(error.contains("--construction-limit"), "{error}");
        }
    }

    #[test]
    fn later_stop_cli_exports_aggregates_at_export_threshold() {
        let dir = std::env::temp_dir().join(format!("spark-later-stop-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let input = dir.join("input.agg");
        let output = dir.join("output.agg");
        let mut splats = GsplatArray::new();
        for i in 0..64 {
            splats.splats.push(Gsplat {
                center: [(i % 8) as f32 * 0.1, (i / 8) as f32 * 0.1, 0.0].into(),
                opacity: f16::from_f32(0.7), rgb: [f16::from_f32(0.5); 3],
                ln_scales: [f16::from_f32(-2.0); 3],
                quaternion: [0.0, 0.0, 0.0, 1.0].map(f16::from_f32),
            });
        }
        write(input.to_str().unwrap(), [0.0; 3], &splats).unwrap();
        run(&["--aggregation-tile".to_owned(), "--origin=0,0,0".to_owned(),
            "--threshold=0.5".to_owned(), "--construction-limit=1".to_owned(),
            format!("--input={}", input.display()), format!("--output={}", output.display())]).unwrap();
        let mut result = GsplatArray::new();
        read(output.to_str().unwrap(), [0.0; 3], &mut result).unwrap();
        assert!(result.len() > 0 && result.len() < splats.len());
        assert!((0..result.len()).all(|i| result.get(i).feature_size() <= 0.5));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn raw_state_roundtrip_preserves_opacity_and_log_scales() {
        let path = std::env::temp_dir().join(format!("spark-aggregation-{}.bin", std::process::id()));
        let path = path.to_str().unwrap();
        let mut a = GsplatArray::new();
        a.splats.push(Gsplat { center: [1.25, 2.5, 3.0].into(), opacity: f16::from_f32(3.0),
            rgb: [f16::from_f32(0.2); 3], ln_scales: [-12.0, f32::NEG_INFINITY, 2.0].map(f16::from_f32),
            quaternion: [0.0, 0.0, 0.0, 1.0].map(f16::from_f32) });
        let origin = [600000.0, 4800000.0, 0.0];
        write(path, origin, &a).unwrap();
        let mut b = GsplatArray::new();
        read(path, origin, &mut b).unwrap();
        assert_eq!(a.splats[0].center, b.splats[0].center);
        assert_eq!(a.splats[0].opacity, b.splats[0].opacity);
        assert_eq!(a.splats[0].ln_scales, b.splats[0].ln_scales);
        fs::remove_file(path).unwrap();
    }
}
