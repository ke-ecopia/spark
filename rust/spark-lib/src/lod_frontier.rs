use crate::{
    ordering::morton_coord16_to_index,
    tsplat::{Tsplat, TsplatArray},
};

/// Select a cut through an LoD tree whose splats do not exceed the requested
/// feature size unless a larger leaf has no finer replacement.
pub fn feature_size_frontier<TA: TsplatArray>(
    splats: &TA,
    max_feature_size: f32,
) -> Vec<usize> {
    assert!(max_feature_size.is_finite() && max_feature_size > 0.0);
    if !splats.has_children() {
        return (0..splats.len()).collect();
    }
    let roots = if splats.len() == 0 { vec![] } else { vec![0] };
    feature_size_frontier_from_roots(splats, &roots, max_feature_size)
}

/// Select one non-overlapping cut across all roots of a bounded forest.
pub fn feature_size_frontier_from_roots<TA: TsplatArray>(
    splats: &TA, roots: &[usize], max_feature_size: f32,
) -> Vec<usize> {
    assert!(max_feature_size.is_finite() && max_feature_size > 0.0);

    if splats.len() == 0 {
        return Vec::new();
    }
    let mut selected = Vec::new();
    let mut pending: Vec<_> = roots.iter().rev().copied().collect();

    while let Some(index) = pending.pop() {
        let children = if splats.has_children() { splats.get_children(index) } else { Default::default() };
        if splats.get(index).feature_size() <= max_feature_size || children.is_empty() {
            selected.push(index);
            continue;
        }

        pending.extend(children.into_iter().rev());
    }

    selected
}

/// Return the original leaf splats retained by the logical LoD tree.
pub fn leaf_indices<TA: TsplatArray>(splats: &TA) -> Vec<usize> {
    if !splats.has_children() {
        return (0..splats.len()).collect();
    }
    (0..splats.len())
        .filter(|&index| splats.get_children(index).is_empty())
        .collect()
}

/// Order a selected cut spatially before fixed-size page slicing.
pub fn spatially_order_indices<TA: TsplatArray>(
    splats: &TA,
    indices: &[usize],
) -> Vec<usize> {
    if indices.len() < 2 {
        return indices.to_vec();
    }

    let mut min = splats.get(indices[0]).center();
    let mut max = min;
    for &index in &indices[1..] {
        let center = splats.get(index).center();
        min = min.min(center);
        max = max.max(center);
    }
    let extent = max - min;

    let quantize = |value: f32, axis_min: f32, axis_extent: f32| -> u16 {
        if axis_extent <= f32::EPSILON {
            return 0;
        }
        (((value - axis_min) / axis_extent).clamp(0.0, 1.0) * u16::MAX as f32)
            .round() as u16
    };

    let mut ordered = indices.to_vec();
    ordered.sort_by_key(|&index| {
        let center = splats.get(index).center();
        (
            morton_coord16_to_index([
                quantize(center.x, min.x, extent.x),
                quantize(center.y, min.y, extent.y),
                quantize(center.z, min.z, extent.z),
            ]),
            index,
        )
    });
    ordered
}

/// Experimental binary spatial partitioning aligned to fixed-capacity pages.
/// Splits on the longest center extent, keeping full pages except the final one.
/// Use two spatial dimensions for XY partitioning, or three for full XYZ.
/// Morton order within each page retains locality for attribute compression.
/// This only permutes indices; it does not aggregate or quantize splats.
pub fn spatially_partitioned_indices<TA: TsplatArray>(
    splats: &TA,
    indices: &[usize],
    page_capacity: usize,
    spatial_dimensions: usize,
) -> Vec<usize> {
    assert!(page_capacity > 0);
    assert!((2..=3).contains(&spatial_dimensions));
    fn partition<TA: TsplatArray>(splats: &TA, indices: &mut [usize], capacity: usize, dimensions: usize) {
        if indices.len() <= capacity {
            indices.copy_from_slice(&spatially_order_indices(splats, indices));
            return;
        }
        let mut min = splats.get(indices[0]).center();
        let mut max = min;
        for &index in &indices[1..] {
            let center = splats.get(index).center();
            min = min.min(center);
            max = max.max(center);
        }
        let extent = (max - min).to_array();
        let mut axis = 0;
        for candidate in 1..dimensions {
            if extent[candidate] > extent[axis] { axis = candidate; }
        }
        // Splitting on page multiples prevents the next fixed-size RAD slice
        // from straddling two spatial partitions and avoids extra partial pages.
        let split = (indices.len().div_ceil(capacity) / 2) * capacity;
        indices.select_nth_unstable_by(split, |&a, &b| {
            splats.get(a).center()[axis].total_cmp(&splats.get(b).center()[axis])
                .then(a.cmp(&b))
        });
        let (left, right) = indices.split_at_mut(split);
        partition(splats, left, capacity, dimensions);
        partition(splats, right, capacity, dimensions);
    }
    let mut ordered = indices.to_vec();
    partition(splats, &mut ordered, page_capacity, spatial_dimensions);
    ordered
}

#[cfg(test)]
mod tests {
    use glam::{Quat, Vec3A};

    use super::{feature_size_frontier, feature_size_frontier_from_roots, leaf_indices, spatially_order_indices, spatially_partitioned_indices};
    use crate::{
        gsplat::{Gsplat, GsplatArray},
        tsplat::TsplatArray,
    };

    fn make_splat(feature_size: f32) -> Gsplat {
        Gsplat::new(
            Vec3A::ZERO,
            1.0,
            Vec3A::ONE,
            Vec3A::splat(feature_size / 2.0),
            Quat::IDENTITY,
        )
    }

    #[test]
    fn selects_a_complete_feature_size_cut() {
        let mut splats = GsplatArray::new_capacity(7, 0);
        for feature_size in [16.0, 8.0, 4.0, 2.0, 2.0, 1.0, 1.0] {
            splats.push_splat(make_splat(feature_size), None, None, None);
        }
        splats.prepare_children();
        splats.set_children(0, &[1, 2]);
        splats.set_children(1, &[3, 4]);
        splats.set_children(2, &[5, 6]);

        assert_eq!(feature_size_frontier(&splats, 5.0), vec![3, 4, 2]);
        assert_eq!(feature_size_frontier(&splats, 20.0), vec![0]);
    }

    #[test]
    fn retains_an_oversized_leaf() {
        let mut splats = GsplatArray::new_capacity(1, 0);
        splats.push_splat(make_splat(16.0), None, None, None);

        assert_eq!(feature_size_frontier(&splats, 1.0), vec![0]);
        assert_eq!(leaf_indices(&splats), vec![0]);
    }

    #[test]
    fn empty_source_has_no_leaves() {
        let splats = GsplatArray::new_capacity(0, 0);
        assert!(leaf_indices(&splats).is_empty());
    }

    #[test]
    fn explicit_roots_are_respected_without_child_storage() {
        let mut splats = GsplatArray::new_capacity(2, 0);
        for size in [1.0, 2.0] {
            splats.push_splat(make_splat(size), None, None, None);
        }
        assert_eq!(feature_size_frontier(&splats, 1.0), vec![0, 1]);
        assert_eq!(feature_size_frontier_from_roots(&splats, &[1], 1.0), vec![1]);
        assert!(feature_size_frontier_from_roots(&splats, &[], 1.0).is_empty());
    }

    #[test]
    fn returns_only_leaf_indices() {
        let mut splats = GsplatArray::new_capacity(3, 0);
        for feature_size in [4.0, 1.0, 1.0] {
            splats.push_splat(make_splat(feature_size), None, None, None);
        }
        splats.prepare_children();
        splats.set_children(0, &[1, 2]);

        assert_eq!(leaf_indices(&splats), vec![1, 2]);
    }

    #[test]
    fn spatial_order_is_deterministic_and_local() {
        let mut splats = GsplatArray::new_capacity(4, 0);
        for x in [10.0, 0.0, 11.0, 1.0] {
            let mut splat = make_splat(1.0);
            splat.center.x = x;
            splats.push_splat(splat, None, None, None);
        }

        assert_eq!(spatially_order_indices(&splats, &[0, 1, 2, 3]), vec![1, 3, 0, 2]);
    }

    #[test]
    fn partitions_preserve_indices_and_page_count_for_partial_pages() {
        let mut splats = GsplatArray::new_capacity(35, 0);
        for i in 0..35 {
            let mut splat = make_splat(1.0);
            splat.center.x = ((i * 17) % 35) as f32;
            splats.push_splat(splat, None, None, None);
        }
        for n in [0usize, 1, 4, 5, 8, 9, 17, 35] {
            let indices: Vec<_> = (0..n).collect();
            let ordered = spatially_partitioned_indices(&splats, &indices, 4, 3);
            let mut sorted = ordered.clone(); sorted.sort_unstable();
            assert_eq!(sorted, indices);
            assert_eq!(ordered.chunks(4).count(), n.div_ceil(4));
            let reversed: Vec<_> = indices.iter().rev().copied().collect();
            assert_eq!(ordered, spatially_partitioned_indices(&splats, &reversed, 4, 3));
            let maxima: Vec<_> = ordered.chunks(4).map(|page| page.iter()
                .map(|&i| splats.splats[i].center.x).fold(f32::NEG_INFINITY, f32::max)).collect();
            assert!(maxima.windows(2).all(|w| w[0] <= w[1]));
        }
    }

    #[test]
    fn degenerate_centers_are_stable_and_subsets_are_preserved() {
        let mut splats = GsplatArray::new_capacity(10, 0);
        for _ in 0..10 { splats.push_splat(make_splat(1.0), None, None, None); }
        assert_eq!(spatially_partitioned_indices(&splats, &[9, 5, 3, 1, 7], 2, 3), vec![1, 3, 5, 7, 9]);
    }

    #[test]
    #[should_panic]
    fn zero_page_capacity_is_rejected() {
        spatially_partitioned_indices(&GsplatArray::new_capacity(0, 0), &[], 0, 3);
    }

    #[test]
    fn xy_partition_ignores_height_when_splitting_pages() {
        let mut splats = GsplatArray::new_capacity(4, 0);
        for (x, z) in [(0.0, 0.0), (1.0, 1000.0), (10.0, 0.0), (11.0, 1000.0)] {
            let mut s = make_splat(1.0); s.center.x = x; s.center.z = z;
            splats.push_splat(s, None, None, None);
        }
        let ordered = spatially_partitioned_indices(&splats, &[0, 1, 2, 3], 2, 2);
        let mut left = ordered[..2].to_vec(); left.sort_unstable();
        assert_eq!(left, vec![0, 1]);
        assert_ne!(ordered, spatially_partitioned_indices(&splats, &[0, 1, 2, 3], 2, 3));
    }
}
