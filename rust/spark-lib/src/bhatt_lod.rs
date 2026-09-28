use std::collections::BinaryHeap;

use ahash::AHashMap;
use glam::I64Vec3;
use ordered_float::OrderedFloat;
use smallvec::{SmallVec, smallvec};

use crate::tsplat::{Tsplat, TsplatArray};

const MERGE_BASE: f32 = 2.0;

fn profiling_enabled() -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    { std::env::var("SPARK_PROFILE_LOD").is_ok_and(|value| value == "1") }
    #[cfg(target_arch = "wasm32")]
    { false }
}

pub fn compute_lod_tree<TA: TsplatArray>(splats: &mut TA, lod_base: f32, logger: impl Fn(&str)) {
    compute_lod(splats, lod_base, None, false, profiling_enabled(), logger);
}

/// Experimental bounded quality aggregation. Returned roots cover every source
/// leaf exactly once; all requested cuts must be selected from this same forest.
pub fn compute_lod_forest<TA: TsplatArray>(
    splats: &mut TA, lod_base: f32, max_feature_size: f32, logger: impl Fn(&str),
) -> Vec<usize> {
    assert!(max_feature_size.is_finite() && max_feature_size > 0.0);
    assert!(lod_base.is_finite() && lod_base > 1.0);
    assert!(!splats.has_children(), "bounded aggregation requires child-free source splats");
    compute_lod(splats, lod_base, Some(max_feature_size), false, profiling_enabled(), logger)
}

/// Experimental original-merge prefix: finish the first power-of-two grid
/// pass at or above construction_limit, without rejecting oversized merges.
/// Select the export frontier separately. This is not a full-tree equivalence
/// guarantee: feature size is not proven monotonic through future ancestors.
pub fn compute_lod_forest_later_stop<TA: TsplatArray>(
    splats: &mut TA, lod_base: f32, construction_limit: f32, logger: impl Fn(&str),
) -> Vec<usize> {
    assert!(construction_limit.is_finite() && construction_limit > 0.0);
    assert!(lod_base.is_finite() && lod_base > 1.0);
    assert!(!splats.has_children(), "later-stop aggregation requires child-free source splats");
    compute_lod(splats, lod_base, Some(construction_limit), true, profiling_enabled(), logger)
}

fn compute_lod<TA: TsplatArray>(
    splats: &mut TA, lod_base: f32, max_feature_size: Option<f32>, later_stop: bool,
    profile: bool, logger: impl Fn(&str),
) -> Vec<usize> {
    let initial_len = splats.len();
    logger(&format!("bhatt_lod::compute_lod_tree: initial_len={}", initial_len));

    if initial_len == 0 {
        return Vec::new();
    }

    let sort_started = profile.then(std::time::Instant::now);
    splats.sort_by(|s| s.feature_size());
    splats.prepare_children();
    if let Some(started) = sort_started {
        logger(&format!("LOD_PROFILE {}", serde_json::json!({
            "phase": "sort_prepare", "input_splats": initial_len,
            "elapsed_seconds": started.elapsed().as_secs_f64(),
        })));
    }
    logger(&format!("Sorted and prepared splats"));

    let mut is_active = Vec::with_capacity(splats.len() * 2 - 1);
    is_active.resize(splats.len(), true);

    // Clamp minimum feature size to 10^-6
    let min_feature_size = splats.get(0).feature_size().max(0.000001);
    let level_min = min_feature_size.log(MERGE_BASE).ceil() as i16;
    logger(&format!("level_min: {}, feature_size[0]: {}", level_min, splats.get(0).feature_size()));

    let mut level = level_min;
    let mut frontier = 0;
    let mut active = BinaryHeap::new();
    let mut cells = AHashMap::<I64Vec3, SmallVec<[usize; 8]>>::new();

    loop {
        let pass_started = profile.then(std::time::Instant::now);
        let mut candidate_visits = 0u64;
        let mut similarity_evaluations = 0u64;
        let mut searches = 0u64;
        let mut merges = 0u64;
        let mut rejected_merges = 0u64;
        let step = MERGE_BASE.powf(level as f32);
        let step = if later_stop { step } else { step.min(max_feature_size.unwrap_or(f32::INFINITY)) };

        let frontier_start = frontier;
        while frontier < initial_len {
            if splats.get(frontier).feature_size() > step {
                break;
            }
            frontier += 1;
        }

        if frontier > frontier_start {
            let new_splats: Vec<_> = (frontier_start..frontier).map(|i| {
                let splat = splats.get(i);
                (OrderedFloat(-splat.feature_size()), i)
            }).collect();
            active.extend(new_splats);
        }
        logger(&format!("Level: {}, step: {}, frontier: {} / {}, # active: {}, # splats: {}", level, step, frontier, initial_len, active.len(), splats.len()));

        cells.clear();
        let mut grid_min_max = [I64Vec3::splat(i64::MAX), I64Vec3::splat(i64::MIN)];

        for &(OrderedFloat(_neg_size), index) in active.iter() {
            let splat = splats.get(index);
            let grid = splat.grid(step);
            cells.entry(grid).or_default().push(index);
        }

        let initial_cells = cells.len();
        let initial_active = active.len();
        let mut max_cell_occupancy = if profile { cells.values().map(|v| v.len()).max().unwrap_or(0) } else { 0 };
        let search_started = profile.then(std::time::Instant::now);

        let mut next_active = Vec::new();

        while let Some((OrderedFloat(neg_size), index)) = active.pop() {
            if !is_active[index] {
                continue;
            }

            let grid = splats.get(index).grid(step);
            grid_min_max = [grid_min_max[0].min(grid), grid_min_max[1].max(grid)];

            let mut best = (usize::MAX, -f32::INFINITY, I64Vec3::splat(i64::MAX));
            if profile { searches += 1; }

            for z in (grid[2] - 1)..=(grid[2] + 1) {
                for y in (grid[1] - 1)..=(grid[1] + 1) {
                    for x in (grid[0] - 1)..=(grid[0] + 1) {
                        let g = I64Vec3::new(x, y, z);
                        if let Some(neighbors) = cells.get(&g) {
                            for &neighbor in neighbors.iter() {
                                if profile { candidate_visits += 1; }
                                if is_active[neighbor] && neighbor != index {
                                    if profile { similarity_evaluations += 1; }
                                    let metric = splats.similarity(index, neighbor);
                                    if metric > best.1 {
                                        best = (neighbor, metric, g);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if best.0 != usize::MAX {
                let best_neighbor = best.0;
                let merged = splats.new_merged(&[index, best_neighbor], 0.0);
                if let Some(limit) = max_feature_size.filter(|_| !later_stop) {
                    let size = splats.get(merged).feature_size();
                    if !size.is_finite() || size > limit {
                        if profile { rejected_merges += 1; }
                        // new_merged appends a candidate without changing its
                        // children. Roll it back, leaving both operands live.
                        splats.truncate(merged);
                        next_active.push((OrderedFloat(neg_size), index));
                        continue;
                    }
                }
                // if (merged % 10000) == 0 {
                //     logger(&format!("merged: {}", merged));
                // }

                is_active[index] = false;
                if profile { merges += 1; }
                let cell_index = cells.get_mut(&grid).unwrap();
                cell_index.retain(|x| *x != index);

                is_active[best_neighbor] = false;
                let cell_best_neighbor = cells.get_mut(&best.2).unwrap();
                cell_best_neighbor.retain(|x| *x != best_neighbor);

                is_active.push(true);

                let feature_size = splats.get(merged).feature_size();
                if feature_size > step {
                    next_active.push((OrderedFloat(-feature_size), merged));
                } else {
                    let merged_grid = splats.get(merged).grid(step);
                    let cell = cells.entry(merged_grid).or_default();
                    cell.push(merged);
                    if profile { max_cell_occupancy = max_cell_occupancy.max(cell.len()); }

                    active.push((OrderedFloat(-feature_size), merged));
                }
            } else {
                // Can't find a neighbor to merge, so kick to next level
                next_active.push((OrderedFloat(neg_size), index));
            }
        }

        if let (Some(started), Some(search)) = (pass_started, search_started) {
            logger(&format!("LOD_PROFILE {}", serde_json::json!({
                "phase": "merge_pass", "level": level, "step": step,
                "initial_active": initial_active, "initial_cells": initial_cells,
                "max_cell_occupancy": max_cell_occupancy,
                "searches": searches, "cell_probes": searches * 27,
                "candidate_visits": candidate_visits, "similarity_evaluations": similarity_evaluations,
                "accepted_merges": merges, "rejected_merges": rejected_merges,
                "next_active": next_active.len(), "total_splats": splats.len(),
                "search_merge_seconds": search.elapsed().as_secs_f64(),
                "elapsed_seconds": started.elapsed().as_secs_f64(),
            })));
        }

        level += 1;
        active.extend(next_active);

        if max_feature_size.is_some_and(|limit| step >= limit) {
            break;
        }

        if frontier < initial_len {
            // Still have more input splats to process
            continue;
        }

        if active.len() <= 1 {
            break;
        }
    }

    let root_index = splats.len() - 1;
    if max_feature_size.is_none() {
        logger(&format!("Root index: {}", root_index));
        logger(&format!("Root splat: {:?}", splats.get(root_index)));
    }

    let mut to_output = Vec::with_capacity(splats.len() * 2 - 1);
    // to_output.resize(splats.len(), true);
    to_output.resize(initial_len, true);
    to_output.resize(splats.len(), false);
    if max_feature_size.is_none() {
        to_output[root_index] = true;
    }

    fn recurse_to_output<TA: TsplatArray>(
        splats: &mut TA, index: usize, to_output: &mut Vec<bool>, lod_base: f32,
    ) -> (f32, SmallVec<[usize; 8]>) {
        // let feature_size = splats.get(index).feature_size();
        // let feature_size = splats.get(index).area();
        let feature_size = {
            let splat = splats.get(index);
            splat.area() * splat.opacity()
        };

        let children = splats.get_children(index);
        if children.is_empty() {
            (feature_size, smallvec![index])
        } else {
            let mut new_children: SmallVec<[usize; 8]> = SmallVec::new();
            let mut max_child_feature_size = -f32::INFINITY;

            for &child in children.iter() {
                let (child_feature_size, child_children) = recurse_to_output(splats, child, to_output, lod_base);
                max_child_feature_size = max_child_feature_size.max(child_feature_size);
                new_children.extend(child_children);
            }

            if feature_size >= (max_child_feature_size * lod_base) {
                to_output[index] = true;
            }

            if to_output[index] {
                assert!(new_children.len() <= 65535);
                splats.set_children(index, &new_children);
                (feature_size, smallvec![index])
            } else {
                splats.set_children(index, &[]);
                (max_child_feature_size, new_children)
            }
        }
    }

    if max_feature_size.is_some() {
        let mut roots = Vec::new();
        for (index, &live) in is_active.iter().enumerate() {
            if live {
                let (_, retained) = recurse_to_output(splats, index, &mut to_output, lod_base);
                roots.extend(retained);
            }
        }
        // Remove pruned ancestors, which otherwise look like source leaves
        // after recurse_to_output clears their children, and remap all links.
        let mut indices: Vec<_> = (0..splats.len()).filter(|&i| to_output[i]).collect();
        let count = indices.len();
        let mut remap = vec![usize::MAX; splats.len()];
        for (new, &old) in indices.iter().enumerate() {
            remap[old] = new;
        }
        for &index in &indices {
            let children: SmallVec<[usize; 8]> = splats.get_children(index)
                .iter().map(|&child| remap[child]).collect();
            assert!(children.iter().all(|&child| child != usize::MAX));
            splats.set_children(index, &children);
        }
        for root in &mut roots {
            *root = remap[*root];
        }
        indices.extend((0..splats.len()).filter(|&i| !to_output[i]));
        splats.permute(&indices);
        splats.truncate(count);
        if later_stop {
            logger(&format!("Later-stop forest: {} roots, {} retained splats, construction limit {}",
                roots.len(), count, max_feature_size.unwrap()));
        } else {
            logger(&format!("Bounded forest: {} roots, {} retained splats, maximum feature size {}",
                roots.len(), count, max_feature_size.unwrap()));
        }
        return roots;
    }

    let (_root_feature_size, _root_children) = recurse_to_output(splats, root_index, &mut to_output, lod_base);

    let output_count = to_output.iter().filter(|&&b| b).count();
    logger(&format!("Output set: {} / {}", output_count, splats.len()));
    logger(&format!("LoD growth factor: {}", output_count as f32 / initial_len as f32));

    let mut indices = Vec::new();

    fn recurse_indices<TA: TsplatArray>(
        splats: &mut TA, index: usize, to_output: &Vec<bool>, indices: &mut Vec<usize>,
        limit_size: f32, frontier: &mut Vec<usize>,
    ) {
        if splats.get(index).feature_size() < limit_size {
            frontier.push(index);
            return;
        }

        let mut children = splats.get_children(index);
        if children.is_empty() {
            return;
        }

        let new_children: SmallVec<[usize; 8]> = (indices.len()..(indices.len() + children.len())).collect();
        splats.set_children(index, &new_children);

        children.sort();
        for &child in children.iter() {
            indices.push(child);
        }

        for child in children {
            recurse_indices(splats, child, to_output, indices, limit_size, frontier);
        }
    }

    indices.push(root_index);
    let mut limit_size = splats.get(root_index).feature_size();
    let mut frontier = vec![root_index];

    loop {
        logger(&format!("Pruning from limit_size={}, # frontier={}", limit_size, frontier.len()));
        let mut next_frontier = Vec::new();
        for index in frontier.drain(..) {
            recurse_indices(splats, index, &to_output, &mut indices, limit_size, &mut next_frontier);
        }

        if next_frontier.is_empty() {
            break;
        }
        limit_size = limit_size / 4.0;
        frontier = next_frontier;
    }

    assert_eq!(indices.len(), output_count);

    for (index, &to_output) in to_output.iter().enumerate() {
        if !to_output {
            indices.push(index);
        }
    }

    splats.permute(&indices);
    splats.truncate(output_count);
    logger(&format!("Truncated to output_count={}", output_count));

    let mut total_children = 0u64;
    let mut num_interior = 0;
    for i in 0..splats.len() {
        let num_children = splats.get_children(i).len();
        if num_children > 0 {
            num_interior += 1;
            total_children += num_children as u64;
        }
    }
    let avg_children = total_children as f64 / num_interior as f64;
    logger(&format!("Average children per interior splat: {}", avg_children));

    logger(&format!("Root #children: {}", splats.get_children(0).len()));
    vec![0]
}

#[cfg(test)]
mod bounded_tests {
    use super::*;
    use glam::{Quat, Vec3A};
    use crate::{gsplat::{Gsplat, GsplatArray}, lod_frontier};

    fn fixture() -> GsplatArray {
        let mut splats = GsplatArray::new_capacity(129, 0);
        for index in 0..128 {
            let center = Vec3A::new((index % 16) as f32 * 0.15, (index / 16) as f32 * 0.15, 0.0);
            splats.push_splat(Gsplat::new(center, 0.7, Vec3A::ONE,
                Vec3A::new(0.1, 0.1, 0.0), Quat::IDENTITY), None, None, None);
        }
        splats.push_splat(Gsplat::new(Vec3A::splat(100.0), 0.7, Vec3A::ONE,
            Vec3A::new(10.0, 10.0, 0.0), Quat::IDENTITY), None, None, None);
        splats
    }

    fn descendants<TA: TsplatArray>(splats: &TA, cut: &[usize]) -> Vec<usize> {
        let mut pending = cut.to_vec();
        let mut leaves = Vec::new();
        let mut visited = std::collections::HashSet::new();
        while let Some(index) = pending.pop() {
            assert!(visited.insert(index), "overlap or cycle in cut");
            let children = splats.get_children(index);
            if children.is_empty() { leaves.push(index); } else { pending.extend(children); }
        }
        leaves.sort();
        leaves
    }

    #[test]
    fn profiling_preserves_output_and_reports_search_work() {
        for (limit, later_stop) in [(None, false), (Some(1.3), false), (Some(1.3), true)] {
            let mut baseline = fixture();
            let roots = compute_lod(&mut baseline, 1.75, limit, later_stop, false, |_| {});
            let mut profiled = fixture();
            let records = std::cell::RefCell::new(Vec::new());
            let profiled_roots = compute_lod(&mut profiled, 1.75, limit, later_stop, true, |s| {
                if let Some(json) = s.strip_prefix("LOD_PROFILE ") {
                    records.borrow_mut().push(serde_json::from_str::<serde_json::Value>(json).unwrap());
                }
            });
            assert_eq!(roots, profiled_roots);
            assert_eq!(baseline.len(), profiled.len());
            for i in 0..baseline.len() {
                assert_eq!(format!("{:?}", baseline.get(i)), format!("{:?}", profiled.get(i)));
                assert_eq!(baseline.get_children(i), profiled.get_children(i));
            }
            let records = records.borrow();
            assert_eq!(records[0]["phase"], "sort_prepare");
            let mut merges = 0;
            for record in &records[1..] {
                assert_eq!(record["phase"], "merge_pass");
                let evaluations = record["similarity_evaluations"].as_u64().unwrap();
                assert!(record["candidate_visits"].as_u64().unwrap() >= evaluations);
                assert_eq!(record["cell_probes"].as_u64().unwrap(), record["searches"].as_u64().unwrap() * 27);
                assert!(record["elapsed_seconds"].as_f64().unwrap() >= record["search_merge_seconds"].as_f64().unwrap());
                merges += record["accepted_merges"].as_u64().unwrap();
            }
            assert!(merges > 0);
        }
    }

    #[test]
    fn later_stop_preserves_coverage_and_allows_threshold_crossing() {
        let mut splats = fixture();
        let count = splats.len();
        let roots = compute_lod_forest_later_stop(&mut splats, 1.75, 2.0, |_| {});
        let leaves = lod_frontier::leaf_indices(&splats);
        assert_eq!(leaves.len(), count);
        assert_eq!(descendants(&splats, &roots), leaves);
        assert!(roots.len() > 1, "must stop before building a global root");
        assert!((0..splats.len()).any(|i| !splats.get_children(i).is_empty()
            && splats.get(i).feature_size() > 0.4));
        for limit in [1.3, 0.4, 0.01] {
            let cut = lod_frontier::feature_size_frontier_from_roots(&splats, &roots, limit);
            assert_eq!(descendants(&splats, &cut), leaves);
            assert!(cut.iter().all(|&i| splats.get_children(i).is_empty()
                || splats.get(i).feature_size() <= limit));
        }
    }

    #[test]
    fn later_stop_uses_original_grid_passes_and_handles_empty_input() {
        let mut empty = GsplatArray::new();
        assert!(compute_lod_forest_later_stop(&mut empty, 1.75, 1.3, |_| {}).is_empty());
        let full_log = std::cell::RefCell::new(Vec::new());
        let later_log = std::cell::RefCell::new(Vec::new());
        compute_lod_tree(&mut fixture(), 1.75, |s| {
            if s.starts_with("Level:") { full_log.borrow_mut().push(s.to_owned()); }
        });
        compute_lod_forest_later_stop(&mut fixture(), 1.75, 1.3, |s| {
            if s.starts_with("Level:") { later_log.borrow_mut().push(s.to_owned()); }
        });
        assert!(full_log.borrow().starts_with(&later_log.borrow()));
        assert!(later_log.borrow().last().unwrap().contains("step: 2,"));
        assert!(later_log.borrow().len() < full_log.borrow().len());
    }

    #[test]
    fn bounded_forest_aggregates_and_preserves_every_leaf_at_every_cut() {
        let mut splats = fixture();
        let initial_count = splats.len();
        let mut original: Vec<_> = (0..initial_count).map(|i| format!("{:?}", splats.get(i))).collect();
        original.sort();
        let roots = compute_lod_forest(&mut splats, 1.75, 1.3, |_| {});
        let leaves = lod_frontier::leaf_indices(&splats);
        assert_eq!(leaves.len(), initial_count);
        let mut retained: Vec<_> = leaves.iter().map(|&i| format!("{:?}", splats.get(i))).collect();
        retained.sort();
        assert_eq!(retained, original);
        assert!(roots.len() < initial_count, "must actually produce aggregates");
        assert!(roots.len() > 1, "no artificial global root");
        for index in 0..splats.len() {
            if !splats.get_children(index).is_empty() {
                assert!(splats.get(index).feature_size() <= 1.3);
            }
        }
        let mut previous_cut = roots.clone();
        for limit in [1.3, 0.8, 0.4, 0.1] {
            let cut = lod_frontier::feature_size_frontier_from_roots(&splats, &roots, limit);
            assert_eq!(descendants(&splats, &cut), leaves);
            for &node in &cut {
                let children = splats.get_children(node);
                assert!(children.is_empty() || splats.get(node).feature_size() <= limit);
            }
            for &parent in &previous_cut {
                let region = descendants(&splats, &[parent]);
                let mut covered = Vec::new();
                for &node in &cut {
                    let child_region = descendants(&splats, &[node]);
                    if child_region.iter().all(|leaf| region.contains(leaf)) {
                        covered.extend(child_region);
                    }
                }
                covered.sort();
                assert_eq!(covered, region, "finer cut must refine, not cross a prior cut");
            }
            previous_cut = cut;
        }
    }

    #[test]
    fn empty_single_and_oversized_inputs_are_retained() {
        let mut empty = GsplatArray::new_capacity(0, 0);
        assert!(compute_lod_forest(&mut empty, 1.75, 1.0, |_| {}).is_empty());
        let mut splats = fixture();
        let count = splats.len();
        let roots = compute_lod_forest(&mut splats, 1.75, 0.01, |_| {});
        assert_eq!(roots.len(), count);
        assert_eq!(splats.len(), count);
        splats.truncate(1);
        splats.clear_children();
        assert_eq!(compute_lod_forest(&mut splats, 1.75, 0.01, |_| {}), vec![0]);
    }

    #[test]
    fn full_tree_entry_point_keeps_its_single_root_contract() {
        let mut splats = fixture();
        compute_lod_tree(&mut splats, 1.75, |_| {});
        assert_eq!(descendants(&splats, &[0]), lod_frontier::leaf_indices(&splats));
    }

    #[test]
    fn bounded_compact_splats_preserve_leaf_coverage() {
        let mut input = fixture();
        let count = input.len();
        let mut splats = crate::csplat::CsplatArray::new_encoding(None);
        crate::decoder::copy_getter_to_receiver(&mut input, &mut splats).unwrap();
        let roots = compute_lod_forest(&mut splats, 1.75, 1.3, |_| {});
        let leaves = lod_frontier::leaf_indices(&splats);
        assert_eq!(leaves.len(), count);
        assert!(roots.len() < count);
        assert_eq!(descendants(&splats, &roots), leaves);
    }
}
