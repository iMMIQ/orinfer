//! Bounded request-local proposals copied from an earlier token suffix.
//! The target model still verifies every token; this never commits a lookup.
use std::collections::{HashMap, VecDeque};

const KEY: usize = 4;
const CONTEXT: usize = 8;
const MAX_MATCH: usize = 16;
const SAMPLED_CONTEXT: usize = 4;
const WINDOW: usize = 16384;
const COOLDOWN: usize = 5;
const SAMPLED_COOLDOWN: usize = 1;
const SAMPLED_COLD_CONTEXT: usize = 4;

#[derive(Default)]
pub(super) struct PromptLookup {
    index: HashMap<[u32; KEY], VecDeque<usize>>,
    skip1_index: HashMap<[u32; 3], VecDeque<usize>>,
    skip2_index: HashMap<[u32; 3], VecDeque<usize>>,
    order: VecDeque<([u32; KEY], usize)>,
    indexed: usize,
    misses: usize,
    cooldown: usize,
    hot: bool,
    streak: usize,
}

impl PromptLookup {
    pub fn propose(&mut self, history: &[u32], count: usize) -> Option<Vec<u32>> {
        self.propose_after_match(history, count, KEY, false)
            .map(|(v, _)| v)
    }

    #[cfg(test)]
    pub fn propose_confident(&mut self, history: &[u32], count: usize) -> Option<Vec<u32>> {
        self.propose_after_match(history, count, SAMPLED_CONTEXT, false)
            .map(|(v, _)| v)
    }

    /// Returns `(proposal, matched_len, recommended_width)` using strictly
    /// request-local matches, escalating verify width on proven exact-copy
    /// streaks (`8 -> 13 -> 24`).
    pub fn propose_confident_ranked(
        &mut self,
        history: &[u32],
        count: usize,
    ) -> Option<(Vec<u32>, usize, usize)> {
        if history.len() < KEY || count == 0 {
            return None;
        }
        self.index_history(history);
        let minimum = if self.hot || self.streak > 0 {
            SAMPLED_CONTEXT
        } else {
            SAMPLED_COLD_CONTEXT
        };
        let (end, matched) = self.find(history, count, minimum, true)?;
        let period = history.len() - end;
        let tokens = if period >= count {
            history[end..end + count].to_vec()
        } else {
            (0..count).map(|k| history[end + (k % period)]).collect()
        };
        let desired_width = match self.streak {
            0 => 8,
            1 => 13,
            _ => 24,
        };
        Some((tokens, matched, desired_width))
    }

    pub fn is_hot(&self) -> bool {
        self.hot
    }

    pub fn streak(&self) -> usize {
        self.streak
    }

    pub fn reset_streak(&mut self) {
        self.streak = 0;
    }

    fn index_history(&mut self, history: &[u32]) {
        if history.len() < KEY {
            return;
        }
        // Only append committed history. Neither rejected drafts nor another
        // request's prefix/cache entries enter the index.
        let first = self.indexed.max(history.len().saturating_sub(WINDOW));
        for start in first..=history.len() - KEY {
            let key: [u32; KEY] = history[start..start + KEY].try_into().unwrap();
            let s1 = [key[0], key[2], key[3]];
            let s2 = [key[0], key[1], key[3]];
            self.index.entry(key).or_default().push_back(start);
            self.skip1_index.entry(s1).or_default().push_back(start);
            self.skip2_index.entry(s2).or_default().push_back(start);
            self.order.push_back((key, start));
            while self.order.len() > WINDOW {
                let (old, position) = self.order.pop_front().unwrap();
                let entries = self.index.get_mut(&old).unwrap();
                let removed = entries.pop_front();
                debug_assert_eq!(removed, Some(position));
                if entries.is_empty() {
                    self.index.remove(&old);
                }
                let os1 = [old[0], old[2], old[3]];
                if let Some(e1) = self.skip1_index.get_mut(&os1) {
                    let r1 = e1.pop_front();
                    debug_assert_eq!(r1, Some(position));
                    if e1.is_empty() {
                        self.skip1_index.remove(&os1);
                    }
                }
                let os2 = [old[0], old[1], old[3]];
                if let Some(e2) = self.skip2_index.get_mut(&os2) {
                    let r2 = e2.pop_front();
                    debug_assert_eq!(r2, Some(position));
                    if e2.is_empty() {
                        self.skip2_index.remove(&os2);
                    }
                }
            }
        }
        self.indexed = history.len() - KEY + 1;
    }

    fn propose_after_match(
        &mut self,
        history: &[u32],
        count: usize,
        minimum: usize,
        allow_skip: bool,
    ) -> Option<(Vec<u32>, usize)> {
        if history.len() < KEY || count == 0 {
            return None;
        }
        self.index_history(history);
        self.find(history, count, minimum, allow_skip)
            .map(|(end, matched)| {
                let period = history.len() - end;
                let tokens = if period >= count {
                    history[end..end + count].to_vec()
                } else {
                    (0..count).map(|k| history[end + (k % period)]).collect()
                };
                (tokens, matched)
            })
    }

    pub fn available(&self, history: &[u32], count: usize) -> bool {
        self.find(history, count, CONTEXT, false).is_some()
    }

    fn find(
        &self,
        history: &[u32],
        count: usize,
        minimum: usize,
        allow_skip: bool,
    ) -> Option<(usize, usize)> {
        if history.len() < KEY || count == 0 {
            return None;
        }
        if history.len() < self.cooldown {
            return None;
        }
        let key: [u32; KEY] = history[history.len() - KEY..].try_into().unwrap();
        if let Some(positions) = self.index.get(&key) {
            let mut best_direct = None;
            let mut longest_direct = KEY - 1;
            let mut best_cyclic = None;
            let mut longest_cyclic = KEY - 1;
            for &start in positions.iter().rev().take(64) {
                let end = start + KEY;
                if end >= history.len() {
                    continue;
                }
                let mut matched = KEY;
                while matched < MAX_MATCH
                    && matched < end
                    && history[end - matched - 1] == history[history.len() - matched - 1]
                {
                    matched += 1;
                }
                if end + count <= history.len() {
                    if matched > longest_direct {
                        longest_direct = matched;
                        best_direct = Some((end, matched));
                    }
                    if longest_direct == MAX_MATCH {
                        break;
                    }
                } else if matched > longest_cyclic {
                    longest_cyclic = matched;
                    best_cyclic = Some((end, matched));
                }
            }
            let best = match (best_direct, best_cyclic) {
                (Some(d), Some(c)) if c.1 > d.1 => Some(c),
                (Some(d), _) => Some(d),
                (None, Some(c)) => Some(c),
                (None, None) => None,
            };
            if let Some(hit) = best.filter(|&(_, matched)| matched >= minimum) {
                return Some(hit);
            }
        }
        if allow_skip && minimum <= KEY {
            // Request-local single-token wildcard fallback for near-verbatim
            // edits (e.g., changed line number, variable, or index token).
            // Prefer the candidate with the longest left-context extension.
            let mut best_skip: Option<(usize, usize)> = None;
            for (index, skey) in [
                (&self.skip1_index, [key[0], key[2], key[3]]),
                (&self.skip2_index, [key[0], key[1], key[3]]),
            ] {
                if let Some(positions) = index.get(&skey) {
                    for &start in positions.iter().rev().take(32) {
                        let end = start + KEY;
                        if end >= history.len() {
                            continue;
                        }
                        let mut left = 0usize;
                        while KEY + left < MAX_MATCH
                            && start > left
                            && history[start - 1 - left] == history[history.len() - KEY - 1 - left]
                        {
                            left += 1;
                        }
                        if best_skip.is_none_or(|(_, best_left)| left > best_left) {
                            best_skip = Some((end, left));
                            if KEY + left == MAX_MATCH {
                                break;
                            }
                        }
                    }
                }
            }
            if let Some((end, left)) = best_skip
                && left >= 1
            {
                return Some((end, 3));
            }
        }
        None
    }

    pub fn observe(&mut self, accepted: usize, proposed: usize, progress: usize) {
        self.observe_with_cooldown(accepted, proposed, progress, COOLDOWN);
    }

    pub fn observe_sampled(&mut self, accepted: usize, proposed: usize, progress: usize) {
        self.observe_with_cooldown(accepted, proposed, progress, SAMPLED_COOLDOWN);
    }

    fn observe_with_cooldown(
        &mut self,
        accepted: usize,
        proposed: usize,
        progress: usize,
        cooldown: usize,
    ) {
        self.hot = accepted >= 3;
        if (proposed >= 6 && accepted == proposed) || (proposed >= 12 && accepted >= 10) {
            self.streak = self.streak.saturating_add(1).min(3);
        } else if accepted * 2 < proposed {
            self.streak = 0;
        } else if proposed >= 12 && accepted < 10 {
            self.streak = self.streak.min(1);
        }
        if accepted >= 3 || (accepted > 0 && accepted * 2 >= proposed) {
            self.misses = 0;
        } else {
            self.misses += if accepted == 0 { 2 } else { 1 };
            if self.misses >= 3 {
                self.cooldown = progress.saturating_add(cooldown);
                self.misses = 0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn longest_context_wins_and_only_existing_continuations_are_proposed() {
        let mut lookup = PromptLookup::default();
        let history = [
            1, 2, 3, 4, 5, 6, 7, 8, 90, 91, 92, 0, 5, 6, 7, 8, 80, 81, 82, 0, 1, 2, 3, 4, 5, 6, 7,
            8,
        ];
        assert_eq!(lookup.propose(&history, 3), Some(vec![90, 91, 92]));
        assert_eq!(PromptLookup::default().propose(&[1, 2, 3, 4], 3), None);
        assert_eq!(PromptLookup::default().propose(&history, 0), None);
    }

    #[test]
    fn index_is_incremental_bounded_and_request_local() {
        let mut lookup = PromptLookup::default();
        let mut history: Vec<_> = (0..WINDOW as u32 * 2).collect();
        assert_eq!(lookup.propose(&history, 3), None);
        assert_eq!(lookup.order.len(), WINDOW - KEY + 1);
        let size = lookup.order.len();
        lookup.propose(&history, 3);
        assert_eq!(lookup.order.len(), size);
        let base = WINDOW as u32 + 1808;
        history.extend_from_slice(&[base, base + 1, base + 2, base + 3]);
        assert_eq!(
            lookup.propose(&history, 3),
            Some(vec![base + 4, base + 5, base + 6])
        );
        assert!(lookup.order.len() <= WINDOW);
        assert_eq!(
            PromptLookup::default().propose(&[base, base + 1, base + 2, base + 3], 3),
            None
        );
    }

    #[test]
    fn repeated_rejections_temporarily_disable_lookup() {
        let history = [1, 2, 3, 4, 8, 9, 1, 2, 3, 4];
        let mut lookup = PromptLookup::default();
        assert_eq!(lookup.propose(&history, 2), Some(vec![8, 9]));
        lookup.observe(0, 2, history.len());
        lookup.observe(0, 2, history.len());
        assert_eq!(lookup.propose(&history, 2), None);
        let mut resumed = history.to_vec();
        resumed.extend_from_slice(&[0; COOLDOWN - 5]);
        resumed.extend_from_slice(&[1, 2, 3, 4]);
        assert_eq!(lookup.propose(&resumed, 2), None);
        resumed.extend_from_slice(&[0; 5]);
        resumed.extend_from_slice(&[1, 2, 3, 4]);
        assert_eq!(lookup.propose(&resumed, 2), Some(vec![0, 0]));
        lookup.observe(1, 2, resumed.len());
        assert_eq!(lookup.misses, 0);
    }

    #[test]
    fn sampled_proposals_admit_seven_matching_tokens_and_keep_the_longest_match() {
        let seven = [
            11, 2, 3, 4, 5, 6, 7, 8, 90, 91, 92, 93, 94, 95, 96, 1, 2, 3, 4, 5, 6, 7, 8,
        ];
        let mut lookup = PromptLookup::default();
        assert_eq!(
            lookup.propose_confident(&seven, 7),
            Some((90..97).collect())
        );
        assert!(!lookup.available(&seven, 7));

        let mut three = seven;
        three[4] = 11;
        assert_eq!(PromptLookup::default().propose_confident(&three, 7), None);

        let mut competing = vec![1, 2, 3, 4, 5, 6, 7, 8, 80, 81, 82, 83, 84, 85, 86];
        competing.extend_from_slice(&seven);
        assert_eq!(
            PromptLookup::default().propose_confident(&competing, 7),
            Some((80..87).collect())
        );
    }

    #[test]
    fn only_long_contexts_offer_a_wider_verification() {
        let history = [
            1, 2, 3, 4, 5, 6, 7, 8, 90, 91, 92, 0, 1, 2, 3, 4, 5, 6, 7, 8,
        ];
        let mut lookup = PromptLookup::default();
        lookup.propose(&history, 3);
        assert!(lookup.available(&history, 3));
        assert!(!PromptLookup::default().available(&history, 3));
        assert!(!lookup.available(&[5, 6, 7, 8], 3));
        lookup.observe(0, 7, history.len());
        lookup.observe(0, 7, history.len());
        assert!(!lookup.available(&history, 3));
    }

    #[test]
    fn sampled_ladder_escalates_on_streaks_and_resets() {
        let mut history: Vec<u32> = (1..=40).collect();
        history.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7]);
        let mut lookup = PromptLookup::default();
        let (proposal, matched, width) = lookup.propose_confident_ranked(&history, 23).unwrap();
        assert_eq!(matched, 7);
        assert_eq!(width, 8);
        assert_eq!(proposal.len(), 23);

        lookup.observe_sampled(7, 7, history.len() + 8);
        assert_eq!(lookup.streak(), 1);
        let (_, _, width2) = lookup.propose_confident_ranked(&history, 23).unwrap();
        assert_eq!(width2, 13);

        lookup.observe_sampled(12, 12, history.len() + 21);
        assert_eq!(lookup.streak(), 2);
        let (_, _, width3) = lookup.propose_confident_ranked(&history, 23).unwrap();
        assert_eq!(width3, 24);

        lookup.reset_streak();
        assert_eq!(lookup.streak(), 0);
        let (_, _, width4) = lookup.propose_confident_ranked(&history, 23).unwrap();
        assert_eq!(width4, 8);
    }
}
