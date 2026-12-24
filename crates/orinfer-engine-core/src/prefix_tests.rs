use super::*;
#[test]
fn image_identity_preserves_text_prefix_and_separates_changed_or_reordered_images() {
    let vision: crate::vision::VisionSpec = serde_json::from_value(serde_json::json!({
        "layout":"deepseek_v41","max_image_tokens":1024,"hidden":5120,
        "patch_size":14,"temporal_patch_size":1,"merge_size":3,"max_patches":9216,
        "max_features":4096,"pixels":"p","grid":"g","length":"n","output":"o",
        "features":"f","feature_index":"i","mrope_positions":"r",
        "plans":[{"patches":9216,"program":"vision"}],"image_token_id":10,
        "vision_start_token_id":10,"vision_end_token_id":10
    }))
    .unwrap();
    let red = crate::vision::ImageInput {
        grid_height: 2,
        grid_width: 4,
        rgb: vec![127; 2 * 4 * 14 * 14 * 3],
        ..Default::default()
    };
    let mut blue = red.clone();
    blue.rgb[0] = 128;
    let images = [red.clone(), blue.clone()];
    let tokens = vision.expand(&[1, 10, 2, 10, 3], &images, 32).unwrap();
    let original = Media::images(&tokens, &images, Some(&vision)).unwrap();
    let same = Media::images(&tokens, &images, Some(&vision)).unwrap();
    let changed = Media::images(&tokens, &[red.clone(), red], Some(&vision)).unwrap();
    let reversed = Media::images(&tokens, &[blue, images[0].clone()], Some(&vision)).unwrap();
    assert_eq!(original, same);
    assert_eq!(original.common_tokens(&same, tokens.len()), tokens.len());
    assert_eq!(original.common_tokens(&changed, tokens.len()), 7);
    assert_eq!(original.common_tokens(&reversed, tokens.len()), 1);
    let mut invalid = tokens;
    invalid[2] = 4;
    assert!(Media::images(&invalid, &images, Some(&vision)).is_err());
}
#[test]
fn decoded_insertion_preserves_its_prompt_but_admission_can_reclaim_it() {
    let mut cache = Cache::new(100);
    let prompt = cache.insert(entry(&[1, 2], &[(1, 10)], true));
    cache.insert(entry(&[1, 2, 3, 4, 5], &[(2, 10)], false));
    assert!(cache.evict_one_except(Some(prompt)).is_some());
    assert_eq!(cache.find(&[1, 2], &Media::default()), Some(prompt));
    assert!(cache.evict_one_except(Some(prompt)).is_none());
    assert_eq!(cache.bytes, 10);
    assert!(cache.evict_one().is_some());
    assert_eq!(cache.bytes, 0);
}
#[derive(Clone)]
struct Blocks(Vec<(u64, usize)>);
impl Resident for Blocks {
    fn allocations(&self, out: &mut BTreeMap<u64, usize>) {
        out.extend(self.0.iter().copied());
    }
}
fn entry(tokens: &[u32], blocks: &[(u64, usize)], valid: bool) -> Entry<Blocks> {
    Entry::new(
        tokens.to_vec(),
        Media::default(),
        Blocks(blocks.to_vec()),
        blocks.iter().map(|b| b.1).sum(),
        tokens.len() - 1,
        valid,
    )
}
#[test]
fn capture_prefers_unproven_continuations_even_when_they_are_recent() {
    let mut cache = Cache::new(100);
    let prompt = cache.insert(entry(&[1], &[(1, 50)], true));
    let tail = cache.insert(entry(&[2, 3, 4, 5], &[(2, 10)], false));
    assert_eq!(cache.victim_except(None), Some(prompt));
    assert_eq!(cache.victim_for_capture(|_| false), Some(tail));
    cache.touch(tail);
    assert_eq!(cache.victim_for_capture(|_| false), Some(prompt));
    assert_eq!(cache.victim_for_capture(|id| id == prompt), Some(tail));
    cache.mark_recent(prompt).unwrap();
    assert_eq!(cache.entries[&prompt].hits, 0);
}

#[test]
fn selects_cheapest_compatible_endpoint_and_preserves_raw_overlap() {
    let mut c = Cache::new(100);
    let a = c.insert(entry(&[1, 2], &[(1, 10)], true));
    let b = c.insert(entry(&[1, 2, 3], &[(2, 10)], true));
    let query = [1, 2, 3, 4];
    assert_eq!(
        c.match_prefix_by(&query, &Media::default(), |e| {
            Some(if e.tokens.len() == 2 { 1. } else { 2. })
        }),
        Match {
            checkpoint: Some(a),
            matched_tokens: 3
        }
    );
    assert_eq!(
        c.match_prefix_by(&query, &Media::default(), |_| None),
        Match {
            checkpoint: None,
            matched_tokens: 3
        }
    );
    assert_eq!(c.find(&query, &Media::default()), Some(b));
}
#[test]
fn splits_branches_and_never_manufactures_an_intermediate_state() {
    let mut c = Cache::new(1000);
    let a = c.insert(entry(&[1, 2, 3, 4], &[(1, 10)], true));
    assert_eq!(
        c.match_prefix(&[1, 2, 3, 9], &Media::default()),
        Match {
            checkpoint: None,
            matched_tokens: 3
        }
    );
    let b = c.insert(entry(&[1, 2], &[(2, 10)], true));
    let d = c.insert(entry(&[1, 2, 3, 9], &[(3, 10)], true));
    assert_eq!(c.find(&[1, 2, 3, 4, 5], &Media::default()), Some(a));
    assert_eq!(c.find(&[1, 2, 3, 8], &Media::default()), Some(b));
    c.remove(b);
    assert_eq!(c.find(&[1, 2, 3, 8], &Media::default()), None);
    assert_eq!(c.find(&[1, 2, 3, 9], &Media::default()), Some(d));
    c.remove(a);
    c.remove(d);
    assert_eq!(c.bytes, 0);
    assert!(c.root.children.is_empty());
}
#[test]
fn image_changes_only_invalidate_the_affected_suffix() {
    let mut c = Cache::new(1000);
    let plain = c.insert(entry(&[1, 2], &[(1, 10)], true));
    let mut a = entry(&[1, 2, 3, 4, 5], &[(2, 10)], true);
    a.media = Media(vec![(2, [1; 32]), (4, [2; 32])]);
    c.insert(a);
    let changed = Media(vec![(2, [1; 32]), (4, [3; 32])]);
    assert_eq!(
        c.match_prefix(&[1, 2, 3, 4, 5, 6], &changed),
        Match {
            checkpoint: Some(plain),
            matched_tokens: 4
        }
    );
    assert_eq!(
        c.match_prefix(&[1, 2, 3, 4, 5, 6], &Media(vec![(2, [9; 32])]))
            .matched_tokens,
        2
    );
}
#[test]
fn byte_budget_counts_shared_blocks_and_has_no_eight_entry_cap() {
    let mut c = Cache::new(1000);
    for i in 1..=20 {
        c.insert(entry(&vec![1; i], &[(1, 100), (i as u64 + 1, 10)], true));
    }
    assert_eq!(c.entries.len(), 20);
    assert_eq!(c.bytes, 300);
    for _ in 0..19 {
        c.evict_one().unwrap();
    }
    assert_eq!(c.bytes, 110);
    c.evict_one();
    assert_eq!(c.bytes, 0);
}
#[test]
fn output_state_requires_an_extension_when_its_head_is_stale() {
    let mut c = Cache::new(100);
    let p = c.insert(entry(&[1, 2], &[(1, 10)], true));
    let g = c.insert(entry(&[1, 2, 3], &[(2, 10)], false));
    assert_eq!(c.find(&[1, 2, 3], &Media::default()), Some(p));
    assert_eq!(c.find(&[1, 2, 3, 4], &Media::default()), Some(g));
    let mut upgraded = entry(&[1, 2, 3], &[(3, 10)], true);
    upgraded.media = Media::default();
    c.insert(upgraded);
    assert_ne!(c.find(&[1, 2, 3], &Media::default()), Some(p));
}
#[test]
fn radix_matches_a_linear_oracle_after_arbitrary_splits_and_evictions() {
    let mut c = Cache::new(1_000_000);
    let mut random = 20261002u64;
    for step in 0..400 {
        random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
        let len = 1 + ((random >> 32) as usize % 12);
        let tokens: Vec<_> = (0..len)
            .map(|i| ((random >> (i * 3 % 48)) % 5) as u32)
            .collect();
        let mut e = entry(&tokens, &[(step + 1, 10)], step % 3 != 0);
        e.media = Media(vec![(2, [(step % 3) as u8; 32])]);
        c.insert(e);
        if step % 4 == 0 {
            c.evict_one();
        }
        let query: Vec<_> = tokens.iter().copied().chain([7]).collect();
        let media = Media(vec![(2, [(step % 2) as u8; 32])]);
        let found = c.match_prefix(&query, &media);
        let mut expected_match = 0;
        let mut expected_checkpoint = 0;
        for e in c.entries.values() {
            let raw = e
                .tokens
                .iter()
                .zip(&query)
                .take_while(|(a, b)| a == b)
                .count();
            let common = e.media.common_tokens(&media, raw);
            expected_match = expected_match.max(common);
            if common == e.tokens.len() && (common < query.len() || e.logits_valid) {
                expected_checkpoint = expected_checkpoint.max(common);
            }
        }
        assert_eq!(
            found.matched_tokens, expected_match,
            "step {step}, query {query:?}, media {media:?}"
        );
        assert_eq!(
            found
                .checkpoint
                .map(|id| c.entries[&id].tokens.len())
                .unwrap_or(0),
            expected_checkpoint
        );
    }
}
#[test]
fn exact_matches_returns_only_same_tokens_and_media() {
    let mut c = Cache::new(1_000_000);
    let m1 = Media(vec![(1, [1u8; 32])]);
    let m2 = Media(vec![(1, [2u8; 32])]);
    let mut a = entry(&[10, 20, 30], &[(1, 10)], false);
    a.media = m1.clone();
    let id_a = c.insert(a);
    let mut b = entry(&[10, 20, 30], &[(2, 10)], true);
    b.media = m1.clone();
    let id_b = c.insert(b);
    let mut diff_media = entry(&[10, 20, 30], &[(3, 10)], true);
    diff_media.media = m2.clone();
    let id_m2 = c.insert(diff_media);
    let mut shorter = entry(&[10, 20], &[(4, 10)], true);
    shorter.media = m1.clone();
    c.insert(shorter);
    let mut longer = entry(&[10, 20, 30, 40], &[(5, 10)], true);
    longer.media = m1.clone();
    c.insert(longer);

    let mut got = c.exact_matches(&[10, 20, 30], &m1);
    got.sort_unstable();
    let mut expected = vec![id_a, id_b];
    expected.sort_unstable();
    assert_eq!(got, expected);
    assert_eq!(c.exact_matches(&[10, 20, 30], &m2), vec![id_m2]);
    assert!(c.exact_matches(&[10, 20, 99], &m1).is_empty());
    assert!(c.exact_matches(&[10], &m1).is_empty());
}
#[test]
fn incremental_accounting_matches_full_recomputation_at_scale() {
    let mut c = Cache::new(100_000_000);
    for i in 1..=600u64 {
        let shared = (i % 17) + 1;
        let tokens = vec![(i % 7) as u32, (i / 7) as u32, (i % 13) as u32];
        c.insert(entry(
            &tokens,
            &[(shared, 1000), (1000 + i, 50)],
            i % 2 == 0,
        ));
        if i % 5 == 0 {
            c.evict_one().unwrap();
        }
    }
    let mut oracle = BTreeMap::new();
    let mut logical = 0usize;
    for e in c.entries.values() {
        e.snapshot.allocations(&mut oracle);
        logical += e.bytes;
    }
    assert_eq!(c.bytes, oracle.values().sum::<usize>());
    assert_eq!(c.resident_with(None), c.bytes);
    let extra = Blocks(vec![(1, 1000), (999_999, 777)]);
    assert_eq!(c.resident_with(Some(&extra)), c.bytes + 777);
    let mut stats = Statistics::default();
    c.update_statistics(&mut stats);
    assert_eq!(stats.logical_bytes, logical);
    assert_eq!(stats.resident_bytes, c.bytes);
    assert_eq!(stats.shared_bytes, logical - c.bytes);
}
#[test]
fn active_lineage_eviction_protects_ancestors_without_penalizing_fresh_checkpoints() {
    let mut c = Cache::new(1000);
    let root = c.insert(entry(&[1, 2], &[(1, 50)], true));
    let mid = c.insert(entry(&[1, 2, 3, 4], &[(2, 50)], false));
    let leaf = c.insert(entry(&[1, 2, 3, 4, 5, 6], &[(3, 50)], false));
    let mut diff_media = entry(&[1, 2, 3, 4], &[(4, 50)], true);
    diff_media.media = Media(vec![(1, [9u8; 32])]);
    let other_media = c.insert(diff_media);
    let stale_other = c.insert(entry(&[7, 8], &[(5, 50)], true));
    let fresh_ckpt = c.insert(entry(&[9, 10], &[(6, 50)], false));

    let mut lineage = std::collections::HashSet::new();
    c.ancestor_ids(leaf, &mut lineage);
    assert!(lineage.contains(&leaf));
    assert!(lineage.contains(&mid));
    assert!(lineage.contains(&root));
    assert!(!lineage.contains(&other_media));
    assert!(!lineage.contains(&stale_other));

    // Active lineage (root/mid/leaf) is never evicted while inactive entries exist.
    // Unlike victim_for_capture, victim_except_with_active does not penalize the
    // brand-new checkpoint (fresh_ckpt, hits==0, logits_valid==false) ahead of older
    // inactive entries (other_media/stale_other).
    let victim = c
        .victim_except_with_active(None, |id| lineage.contains(&id))
        .unwrap();
    assert!(!lineage.contains(&victim));
    assert_ne!(victim, fresh_ckpt);
}

#[test]
fn shared_bank_entries_do_not_hide_resident_bytes_from_eviction() {
    let mb = 1usize << 20;
    let kb = 1usize << 10;
    let mut c = Cache::new(256 * mb);
    let prefix_8k: Vec<u32> = (0..8192).collect();
    let prefix_12k: Vec<u32> = (0..12288).collect();
    let hot_16k: Vec<u32> = (100_000..116_384).collect();

    // Two stale entries share a 64 MiB bank with tiny exclusive metadata.
    let stale_parent = c.insert(entry(&prefix_8k, &[(1, 64 * mb), (2, 256 * kb)], true));
    let stale_child = c.insert(entry(&prefix_12k, &[(1, 64 * mb), (3, 256 * kb)], true));
    // Age the stale pair.
    for i in 0..20u32 {
        let tmp = c.insert(entry(&[900_000 + i], &[(1000 + u64::from(i), kb)], true));
        c.remove(tmp);
    }
    // Insert a fresh, hit standalone prompt holding its own 64 MiB bank.
    let hot = c.insert(entry(&hot_16k, &[(4, 64 * mb)], true));
    c.touch(hot);
    c.touch(hot);

    // Both stale shared-bank entries must be evicted before `hot`, starting
    // with the older, shorter parent so the longer child stays reusable longest.
    assert_eq!(c.victim_except(None), Some(stale_parent));
    c.remove(stale_parent);
    assert_eq!(c.victim_except(None), Some(stale_child));
    c.remove(stale_child);
    assert!(c.entries.contains_key(&hot));

    // Extreme case: two stale entries with zero unique bytes (all banks shared)
    // must still be evicted before a fresh hot standalone entry.
    let mut c2 = Cache::new(256 * mb);
    let z1 = c2.insert(entry(&[1, 2, 3, 4], &[(1, 64 * mb)], true));
    let z2 = c2.insert(entry(&[1, 2, 3, 4, 5, 6], &[(1, 64 * mb)], true));
    let fresh_hot = c2.insert(entry(&[9, 8, 7, 6, 5, 4, 3, 2], &[(2, 64 * mb)], true));
    c2.touch(fresh_hot);
    let v1 = c2.victim_except(None).unwrap();
    assert!(
        v1 == z1 || v1 == z2,
        "evicted hot entry instead of stale shared pair"
    );
    c2.remove(v1);
    let v2 = c2.victim_except(None).unwrap();
    assert_ne!(v2, fresh_hot);
}

#[test]
fn reclaim_for_preserves_parent_sharing_incoming_banks_and_avoids_over_eviction() {
    let mb = 1usize << 20;
    let mut c = Cache::new(100 * mb);
    let parent_tokens: Vec<u32> = (0..4096).collect();
    let other_tokens: Vec<u32> = (10_000..14_096).collect();

    // Parent pins 80 MiB shared bank + 1 MiB metadata; unrelated entry holds 19 MiB.
    let parent = c.insert(entry(&parent_tokens, &[(10, 80 * mb), (11, mb)], true));
    let other = c.insert(entry(&other_tokens, &[(20, 19 * mb)], true));

    // Incoming child reuses bank 10 (80 MiB) and adds 10 MiB tail + 1 MiB metadata.
    let incoming = Blocks(vec![(10, 80 * mb), (12, 10 * mb)]);
    let Reclaim::Ready(evicted) = c.reclaim_for(&incoming, mb) else {
        panic!("expected Ready");
    };
    assert_eq!(evicted.len(), 1);
    assert!(!c.entries.contains_key(&other));
    assert!(c.entries.contains_key(&parent));
    assert_eq!(c.admission(&incoming, mb), Admission::Ready);
}

#[test]
fn reclaim_for_never_evicts_no_progress_entries_when_reclaimable_entries_exist() {
    let mb = 1usize << 20;
    let mut c = Cache::new(100 * mb);
    // Pure subset of incoming banks (0 net bytes reclaimable).
    let pure = c.insert(entry(&[1, 2], &[(10, 60 * mb)], true));
    // Shares bank 20 with incoming, but also holds 20 MiB reclaimable bank 21.
    let mixed = c.insert(entry(&[3, 4], &[(20, 20 * mb), (21, 20 * mb)], true));

    let incoming = Blocks(vec![(10, 60 * mb), (20, 20 * mb), (30, 15 * mb)]);
    let Reclaim::Ready(evicted) = c.reclaim_for(&incoming, 0) else {
        panic!("expected Ready");
    };
    assert_eq!(evicted.len(), 1);
    assert!(!c.entries.contains_key(&mixed));
    assert!(c.entries.contains_key(&pure));
    assert_eq!(c.admission(&incoming, 0), Admission::Ready);
}

#[test]
fn reclaim_for_protects_last_holder_after_shared_bank_refcount_drops_to_one() {
    let mb = 1usize << 20;
    let mut c = Cache::new(90 * mb);
    // Both p1 and p2 share bank 10 (60 MiB), each also holds 10 MiB private.
    // Unrelated x holds 10 MiB private. Total resident = 90 MiB.
    let p1 = c.insert(entry(&[1, 2], &[(10, 60 * mb), (11, 10 * mb)], true));
    let p2 = c.insert(entry(&[1, 2, 3], &[(10, 60 * mb), (12, 10 * mb)], true));
    let x = c.insert(entry(&[9, 8, 7, 6, 5, 4], &[(20, 10 * mb)], true));
    c.touch(x); // Make x slightly hotter than p1/p2.

    // Incoming needs bank 10 (60 MiB) + 20 MiB new = 80 MiB total.
    // Evicting one of {p1, p2} drops bank 10 refs from 2 -> 1, making the
    // surviving holder pin bank 10; the second eviction must take x instead
    // of dropping the last holder of bank 10.
    let incoming = Blocks(vec![(10, 60 * mb), (30, 20 * mb)]);
    let Reclaim::Ready(evicted) = c.reclaim_for(&incoming, 0) else {
        panic!("expected Ready");
    };
    assert_eq!(evicted.len(), 2);
    assert!(!c.entries.contains_key(&x));
    assert!(
        c.entries.contains_key(&p1) ^ c.entries.contains_key(&p2),
        "exactly one holder of shared bank 10 must survive"
    );
    assert!(c.contains_bank(10));
    assert_eq!(c.admission(&incoming, 0), Admission::Ready);
}

#[test]
fn hot_prefix_resists_cold_scan_burst_but_eventually_decays() {
    let mut c = Cache::new(10_000);
    let hot = c.insert(entry(&[1, 2, 3, 4], &[(1, 100)], true));
    for _ in 0..10 {
        c.touch(hot);
    }
    let mut cold_ids = Vec::new();
    for i in 0..25u32 {
        cold_ids.push(c.insert(entry(
            &[100 + i, 2, 3, 4],
            &[(100 + u64::from(i), 100)],
            true,
        )));
    }
    // 25 one-shot cold insertions must not evict a 10-hit hot entry.
    assert_eq!(c.victim_except(None), Some(cold_ids[0]));
    // Remove older cold entries and advance clock past (1 + hits)^2 = 121
    // ticks; once abandoned long enough, `hot` decays below a fresh cold entry.
    for id in cold_ids {
        c.remove(id);
    }
    for i in 25..150u32 {
        let id = c.insert(entry(
            &[100 + i, 2, 3, 4],
            &[(100 + u64::from(i), 100)],
            true,
        ));
        if i < 149 {
            c.remove(id);
        }
    }
    assert_eq!(c.victim_except(None), Some(hot));
}

#[test]
fn reclaim_for_heap_matches_linear_oracle_with_multimodal_and_shared_banks() {
    let mut random = 20261223u64;
    let mut next_rand = || {
        random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
        random
    };
    let budget = 3000usize;
    let mut fast: Cache<Blocks> = Cache::new(budget);
    let mut oracle: Cache<Blocks> = Cache::new(budget);

    for step in 0..120u64 {
        let len = 1 + ((next_rand() >> 32) as usize % 8);
        let tokens: Vec<u32> = (0..len)
            .map(|i| ((next_rand() >> (i * 4 % 40)) % 4) as u32)
            .collect();
        let media = if step % 3 == 0 {
            Media(vec![(1, [(step % 3) as u8; 32])])
        } else {
            Media::default()
        };
        let shared_bank = 1 + (next_rand() % 6);
        let shared_size = 200 + (shared_bank as usize * 50);
        let priv_bank = 1000 + step;
        let priv_size = 50 + ((next_rand() >> 16) as usize % 300);
        let banks = if step % 5 == 0 {
            vec![(shared_bank, shared_size)]
        } else {
            vec![(shared_bank, shared_size), (priv_bank, priv_size)]
        };
        let extra = ((next_rand() >> 24) as usize) % 200;
        let incoming = Blocks(banks.clone());

        // Compare reclaim_for (lazy min-heap) against brute-force step-by-step oracle.
        let fast_res = fast.reclaim_for(&incoming, extra);
        let mut own = BTreeMap::new();
        incoming.allocations(&mut own);
        let oracle_res = if oracle.admission(&incoming, extra) == Admission::TooLarge {
            Reclaim::TooLarge
        } else {
            let mut evicted = Vec::new();
            while oracle.admission(&incoming, extra) == Admission::Reclaim {
                let victim = oracle
                    .victim_for_incoming(None, false, |_| false, Some(&own))
                    .unwrap();
                evicted.push(oracle.remove(victim).unwrap().snapshot);
            }
            Reclaim::Ready(evicted)
        };

        match (fast_res, oracle_res) {
            (Reclaim::TooLarge, Reclaim::TooLarge) => {}
            (Reclaim::Ready(f), Reclaim::Ready(o)) => {
                let f_sig: Vec<_> = f.iter().map(|b| b.0.clone()).collect();
                let o_sig: Vec<_> = o.iter().map(|b| b.0.clone()).collect();
                assert_eq!(f_sig, o_sig, "eviction order diverged at step {step}");
                assert_eq!(fast.bytes, oracle.bytes);
                let f_ids: Vec<_> = fast.entries.keys().copied().collect();
                let o_ids: Vec<_> = oracle.entries.keys().copied().collect();
                assert_eq!(f_ids, o_ids);

                let mut e1 = entry(&tokens, &banks, step % 2 == 0);
                e1.media = media.clone();
                let mut e2 = entry(&tokens, &banks, step % 2 == 0);
                e2.media = media;
                let id1 = fast.insert(e1);
                let id2 = oracle.insert(e2);
                assert_eq!(id1, id2);
                if step % 4 == 0 && !fast.entries.is_empty() {
                    let pick = *fast
                        .entries
                        .keys()
                        .nth(step as usize % fast.entries.len())
                        .unwrap();
                    fast.touch(pick);
                    oracle.touch(pick);
                }
            }
            _ => panic!("admission mismatch at step {step}"),
        }
    }
}

#[test]
fn deep_multiturn_leaf_outlives_stale_cold_prompt_and_older_checkpoints() {
    let mb = 1usize << 20;
    let mut c = Cache::new(512 * mb);
    // Insert a 4K one-shot cold prompt and age it by 1,000 ticks.
    let stale_4k = c.insert(entry(
        &(900_000..904_096).collect::<Vec<u32>>(),
        &[(1, 8 * mb), (2, 2 * mb)],
        true,
    ));
    for i in 0..1000u32 {
        let tmp = c.insert(entry(
            &[1_000_000 + i],
            &[(5000 + u64::from(i), 1024)],
            true,
        ));
        c.remove(tmp);
    }
    // Insert a realistic DSv4.1 64K multi-turn chain:
    // L - 128 checkpoint, L complete prompt (delta=128), and L + 464 generated tail.
    let p_pre: Vec<u32> = (0..65_408).collect();
    let p_full: Vec<u32> = (0..65_536).collect();
    let p_gen: Vec<u32> = (0..66_000).collect();
    let pre = c.insert(entry(&p_pre, &[(10, 128 * mb), (11, 2 * mb)], false));
    let full = c.insert(entry(&p_full, &[(10, 128 * mb), (12, 2 * mb)], true));
    let leaf_gen = c.insert(entry(&p_gen, &[(10, 128 * mb), (13, 2 * mb)], false));

    // Stale 4K cold prompt must be evicted first, never the fresh 64K endpoints.
    assert_eq!(c.victim_except(None), Some(stale_4k));
    c.remove(stale_4k);
    // Within the 64K lineage itself, older shorter intermediate checkpoints
    // shed before the latest generated leaf.
    assert_eq!(c.victim_except(None), Some(pre));
    c.remove(pre);
    assert_eq!(c.victim_except(None), Some(full));
    c.remove(full);
    assert!(c.entries.contains_key(&leaf_gen));
}

#[test]
fn reclaim_for_except_protects_lineage_without_partial_eviction_and_accounts_reclaimable() {
    let mb = 1usize << 20;
    let mut c = Cache::new(100 * mb);
    let root = c.insert(entry(&[1, 2], &[(10, 40 * mb)], false));
    let child = c.insert(entry(&[1, 2, 3, 4], &[(10, 40 * mb), (11, 20 * mb)], true));
    let other = c.insert(entry(&[9, 8], &[(20, 30 * mb)], true));

    // Excluding `child` pins banks 10 and 11 (60 MiB), leaving only bank 20 (30 MiB).
    assert_eq!(
        c.reclaimable_bytes_excluding(|id| id == child || id == root),
        30 * mb
    );
    assert_eq!(
        c.victim_inactive_except(Some(other), |id| id == child || id == root),
        None
    );
    assert_eq!(
        c.victim_inactive_except(None, |id| id == child || id == root),
        Some(other)
    );

    // Incoming needs 50 MiB, which cannot fit alongside protected `child` (60 MiB)
    // in a 100 MiB cache: must return TooLarge WITHOUT evicting `other`.
    let oversized_with_protected = Blocks(vec![(30, 50 * mb)]);
    assert!(matches!(
        c.reclaim_for_except(&oversized_with_protected, 0, Some(child)),
        Reclaim::TooLarge
    ));
    assert!(c.entries.contains_key(&other));
    assert!(c.entries.contains_key(&root));
    assert!(c.entries.contains_key(&child));

    // Incoming needs 35 MiB, which fits once `other` (30 MiB) is evicted,
    // while keeping both `child` and its ancestor `root` intact.
    let fits_with_protected = Blocks(vec![(30, 35 * mb)]);
    let Reclaim::Ready(evicted) = c.reclaim_for_except(&fits_with_protected, 0, Some(child)) else {
        panic!("expected Ready");
    };
    assert_eq!(evicted.len(), 1);
    assert!(!c.entries.contains_key(&other));
    assert!(c.entries.contains_key(&root));
    assert!(c.entries.contains_key(&child));
}
