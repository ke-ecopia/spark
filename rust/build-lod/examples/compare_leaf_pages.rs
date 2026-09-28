//! Compare decoded SH0 leaf payloads independently of page and splat ordering.
use std::{fs, path::Path};
use sha2::{Digest, Sha256};
use spark_lib::{
    decoder::{ChunkReceiver, MultiDecoder},
    gsplat::GsplatArray,
    tsplat::TsplatArray,
};

fn records(manifest: &Path) -> anyhow::Result<Vec<Vec<u32>>> {
    let document: serde_json::Value = serde_json::from_slice(&fs::read(manifest)?)?;
    let mut records = Vec::new();
    for page in document["pages"].as_array().ok_or_else(|| anyhow::anyhow!("No pages"))? {
        let filename = manifest.parent().unwrap().join(page["uri"].as_str().unwrap());
        let bytes = fs::read(&filename)?;
        anyhow::ensure!(bytes.len() as u64 == page["byte_size"].as_u64().unwrap(), "Page size mismatch");
        anyhow::ensure!(format!("sha256:{:x}", Sha256::digest(&bytes)) == page["content_hash"].as_str().unwrap(), "Page hash mismatch");
        let mut decoder = MultiDecoder::new(GsplatArray::new_capacity(0, 0), None, filename.to_str());
        decoder.push(&bytes)?;
        decoder.finish()?;
        let splats = decoder.into_splats();
        anyhow::ensure!(splats.max_sh_degree == 0 && !splats.has_children(), "Only child-free SH0 supported");
        anyhow::ensure!(splats.len() as u64 == page["splat_count"].as_u64().unwrap(), "Page count mismatch");
        for splat in &splats.splats {
            let mut record: Vec<_> = splat.center.to_array().map(f32::to_bits).into();
            record.push(splat.opacity.to_bits() as u32);
            record.extend(splat.rgb.map(|v| v.to_bits() as u32));
            record.extend(splat.ln_scales.map(|v| v.to_bits() as u32));
            record.extend(splat.quaternion.map(|v| v.to_bits() as u32));
            records.push(record);
        }
    }
    records.sort();
    Ok(records)
}

fn main() -> anyhow::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    anyhow::ensure!(args.len() == 3, "Usage: compare_leaf_pages reference.pages.json candidate.pages.json");
    let reference = records(Path::new(&args[1]))?;
    let candidate = records(Path::new(&args[2]))?;
    anyhow::ensure!(reference == candidate, "Decoded leaf records differ (reference {}, candidate {})", reference.len(), candidate.len());
    println!("{}", serde_json::json!({"decoded_splats": reference.len(), "exact_decoded_match": true}));
    Ok(())
}
