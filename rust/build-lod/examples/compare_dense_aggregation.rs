use std::{fs::File, io::{BufReader, Read}, time::Instant};
use half::f16;
use sha2::{Digest, Sha256};
use spark_lib::{bhatt_lod, lod_frontier, gsplat::{Gsplat, GsplatArray}, tsplat::TsplatArray};

fn main() -> anyhow::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    anyhow::ensure!(args.len() >= 6, "mode(full|bounded|later) sample_count origin_xyz cell_xyz raw_files...");
    let limit: usize = args[2].parse()?;
    let origin = args[3].split(',').map(str::parse::<f64>).collect::<Result<Vec<_>, _>>()?;
    let target = args[4].split(',').map(str::parse::<i64>).collect::<Result<Vec<_>, _>>()?;
    anyhow::ensure!(origin.len() == 3 && target.len() == 3, "expected three coordinates");
    let mut splats = GsplatArray::new();
    'files: for path in &args[5..] {
        let mut file = BufReader::new(File::open(path)?);
        let mut header = [0u8; 16];
        file.read_exact(&mut header)?;
        anyhow::ensure!(&header[..8] == b"GSAGG001", "bad raw file");
        let count = u64::from_le_bytes(header[8..].try_into()?);
        for _ in 0..count {
            let mut record = [0u8; 68];
            file.read_exact(&mut record)?;
            let center: [f32; 3] = std::array::from_fn(|d| {
                (f64::from_le_bytes(record[d*8..d*8+8].try_into().unwrap())
                    - origin[d]) as f32
            });
            let cell = center.map(|v| (v / 4.0).floor() as i64);
            if cell.as_slice() != target.as_slice() { continue; }
            let v: [f16; 11] = std::array::from_fn(|i| f16::from_f32(
                f32::from_le_bytes(record[24+i*4..28+i*4].try_into().unwrap())));
            splats.splats.push(Gsplat { center: center.into(), opacity: v[0],
                rgb: [v[1],v[2],v[3]], ln_scales: [v[4],v[5],v[6]],
                quaternion: [v[7],v[8],v[9],v[10]] });
            if splats.len() == limit { break 'files; }
        }
    }
    anyhow::ensure!(splats.len() == limit && limit > 0, "insufficient sample");
    let started = Instant::now();
    let roots = match args[1].as_str() {
        "full" => { bhatt_lod::compute_lod_tree(&mut splats, 1.75, |_| {}); vec![0] },
        "bounded" => bhatt_lod::compute_lod_forest(&mut splats, 1.75, 4.0, |_| {}),
        "later" => bhatt_lod::compute_lod_forest_later_stop(&mut splats, 1.75, 8.0, |_| {}),
        _ => anyhow::bail!("unknown mode"),
    };
    let cut = lod_frontier::feature_size_frontier_from_roots(&splats, &roots, 4.0);
    let seconds = started.elapsed().as_secs_f64();
    let mut records: Vec<_> = cut.iter().map(|&i| format!("{:?}", splats.get(i))).collect();
    records.sort();
    let digest = format!("{:x}", Sha256::digest(records.join("\n").as_bytes()));
    println!("{}", serde_json::json!({"mode":args[1],"input_count":limit,
        "seconds":seconds,"retained_tree_splats":splats.len(),"export_splats":cut.len(),"export_digest":digest}));
    Ok(())
}
