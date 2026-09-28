//! Compare decoded SH0 records without re-encoding either publication.
use std::{fs, path::Path};
use anyhow::{ensure, Context};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use spark_lib::{decoder::{ChunkReceiver, MultiDecoder}, gsplat::GsplatArray, tsplat::TsplatArray};

fn inspect(path: &Path) -> anyhow::Result<Value> {
    let manifest: Value = serde_json::from_slice(&fs::read(path)?)?;
    let mut records = Vec::<[u32; 14]>::new();
    for page in manifest["pages"].as_array().context("pages")? {
        let bytes = fs::read(path.parent().context("parent")?.join(page["uri"].as_str().context("uri")?))?;
        ensure!(bytes.len() as u64 == page["byte_size"].as_u64().context("byte_size")?, "Page size mismatch");
        ensure!(format!("sha256:{:x}", Sha256::digest(&bytes)) == page["content_hash"].as_str().context("hash")?, "Page hash mismatch");
        let mut decoder = MultiDecoder::new(GsplatArray::new_capacity(0, 0), None, Some("page.radc"));
        decoder.push(&bytes)?; decoder.finish()?;
        let splats = decoder.into_splats();
        ensure!(splats.max_sh_degree == 0 && !splats.has_children(), "Expected flat SH0");
        ensure!(splats.splats.len() as u64 == page["splat_count"].as_u64().context("page count")?, "Page count mismatch");
        for s in splats.splats {
            let mut record = [0; 14];
            record[..3].copy_from_slice(&s.center.to_array().map(f32::to_bits));
            for (i, v) in std::iter::once(s.opacity).chain(s.rgb).chain(s.ln_scales).chain(s.quaternion).enumerate() {
                record[i + 3] = v.to_bits() as u32;
            }
            records.push(record);
        }
    }
    ensure!(records.len() as u64 == manifest["splat_count"].as_u64().context("count")?, "Total count mismatch");
    records.sort_unstable();
    let mut hash = Sha256::new();
    for record in &records { for v in record { hash.update(v.to_le_bytes()); } }
    Ok(json!({"count":records.len(), "decoded_hash":format!("{:x}",hash.finalize())}))
}

fn main() -> anyhow::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(args.len() >= 2, "Usage: verify_page_layouts a.pages.json b.pages.json [c.pages.json ...]");
    let results = args.iter().map(|p| inspect(Path::new(p))).collect::<anyhow::Result<Vec<_>>>()?;
    println!("{}", json!({"inputs":args,"results":results,"equal":results.windows(2).all(|x| x[0]==x[1])}));
    ensure!(results.windows(2).all(|x| x[0]==x[1]), "Decoded attributes differ");
    Ok(())
}
