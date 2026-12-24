//! Request-local constraints and target probability reporting. Speculative
//! branches fork the parser; only committed target tokens advance live state.
use super::{Distribution, Options, counter_uniform};

type Result<T> = std::result::Result<T, String>;

pub trait Constraint: Send {
    fn fork(&self) -> Box<dyn Constraint>;
    /// A completed control phase may relinquish masking and resume GPU sampling.
    fn needs_mask(&self) -> bool {
        true
    }
    /// Packed little-endian token bits, matching the model vocabulary.
    fn mask(&mut self) -> Result<Vec<u32>>;
    fn consume(&mut self, token: u32) -> Result<()>;
    fn finished(&self) -> bool;
}

#[derive(Clone, Debug)]
pub struct TokenLogprob {
    pub token: u32,
    pub logprob: f64,
    pub top: Vec<(u32, f64)>,
}

/// Logical target-row policy, independent of CUDA/NPU memory layout.
#[derive(Clone, Default)]
pub struct RowParameters {
    pub mask: Option<std::sync::Arc<[u32]>>,
    pub top_logprobs: Option<usize>,
    pub error: Option<String>,
}
impl RowParameters {
    pub fn processed(&self) -> bool {
        self.mask.is_some() || self.top_logprobs.is_some()
    }
}

pub struct Law {
    pub distribution: Distribution,
    reporting: Option<super::reporting::Report>,
}
#[derive(Default)]
pub struct Decoder {
    constraint: Option<Box<dyn Constraint>>,
    eos_tokens: Vec<u32>,
    eos_hit: bool,
    records: Vec<TokenLogprob>,
    failure: Option<String>,
}
impl Decoder {
    pub fn set_constraint(&mut self, constraint: Box<dyn Constraint>) {
        self.constraint = Some(constraint);
    }
    pub fn set_eos_tokens(&mut self, tokens: Vec<u32>) {
        self.eos_tokens = tokens;
    }
    pub fn is_eos(&self, token: u32) -> bool {
        self.eos_tokens.contains(&token)
    }
    pub fn constrained(&self) -> bool {
        self.constraint.as_ref().is_some_and(|c| c.needs_mask())
    }
    pub fn has_constraint(&self) -> bool {
        self.constraint.is_some()
    }
    pub fn finished(&self) -> bool {
        self.failure.is_some() || self.constraint.as_ref().is_some_and(|c| c.finished())
    }
    /// True once decoding must halt (failure, completed constraint, or committed EOS).
    pub fn stopped(&self) -> bool {
        self.finished() || self.eos_hit
    }
    pub fn failure(&self) -> Option<&str> {
        self.failure.as_deref()
    }
    pub fn fail(&mut self, error: String) {
        self.failure = Some(error);
    }
    pub fn fork(&self) -> Self {
        Self {
            constraint: self.constraint.as_ref().map(|c| c.fork()),
            eos_tokens: self.eos_tokens.clone(),
            eos_hit: self.eos_hit,
            records: vec![],
            failure: None,
        }
    }
    pub fn take_records(&mut self) -> Vec<TokenLogprob> {
        std::mem::take(&mut self.records)
    }
    /// Reuse a validated GPU argmax when it is allowed, or select a singleton
    /// mask without downloading logits. The caller must use unprocessed greedy
    /// sampling without probability reporting and validate finite GPU logits.
    pub fn greedy_candidate(&mut self, selected: u32, vocab: usize) -> Result<Option<u32>> {
        if selected as usize >= vocab {
            return Err("Selected token outside vocabulary".into());
        }
        if !self.constrained() {
            return Ok(Some(selected));
        }
        let result = (|| {
            let mask = self
                .constraint
                .as_mut()
                .expect("Active constraint")
                .mask()?;
            if mask
                .get(selected as usize / 32)
                .is_some_and(|bits| bits & (1 << (selected % 32)) != 0)
            {
                return Ok(Some(selected));
            }
            let mut only = None;
            for (word, &bits) in mask.iter().take(vocab.div_ceil(32)).enumerate() {
                let valid = (vocab - word * 32).min(32);
                let bits = if valid == 32 {
                    bits
                } else {
                    bits & ((1u32 << valid) - 1)
                };
                if bits == 0 {
                    continue;
                }
                if only.is_some() || bits.count_ones() > 1 {
                    return Ok(None);
                }
                only = Some((word * 32 + bits.trailing_zeros() as usize) as u32);
            }
            only.map(Some)
                .ok_or_else(|| "Grammar permits no tokens".to_owned())
        })();
        if let Err(error) = &result {
            self.fail(error.clone());
        }
        result
    }
    pub fn gpu_mask(&mut self) -> Result<Option<Vec<u32>>> {
        let result = self.constraint.as_mut().map(|c| c.mask()).transpose();
        if let Err(error) = &result {
            self.fail(error.clone());
        }
        result
    }
    pub fn law(&mut self, logits: &[f32], history: &[u32], options: &Options) -> Result<Law> {
        options.validate()?;
        self.law_validated(logits, history, options)
    }
    pub fn law_validated(
        &mut self,
        logits: &[f32],
        history: &[u32],
        options: &Options,
    ) -> Result<Law> {
        let mask = match self.constraint.as_mut().map(|c| c.mask()).transpose() {
            Ok(mask) => mask,
            Err(error) => {
                self.fail(error.clone());
                return Err(error);
            }
        };
        let law = if options.top_logprobs.is_none() {
            Distribution::from_validated(logits, history, options, mask.as_deref()).map(
                |distribution| Law {
                    distribution,
                    reporting: None,
                },
            )
        } else {
            super::processed_scores(logits, history, options, mask.as_deref()).map(|mut scores| {
                // Greedy selects an argmax but reports the actual T=1 softmax.
                let reporting = super::reporting::Report::new(&mut scores, logits.len(), options);
                Law {
                    distribution: Distribution::from_scores(logits.len(), scores, options),
                    reporting: Some(reporting),
                }
            })
        };
        if let Err(error) = &law
            && (error == "Grammar permits no tokens"
                || error == "Nonfinite processed sampling logits")
        {
            self.fail(error.clone());
        }
        law
    }
    /// Consume an owned parser fork along the proposal prefix. After an illegal
    /// proposal, dead-end, or termination, remaining rows are unused and need no
    /// masks or reports; an error at a future speculative position never clobbers
    /// earlier valid rows.
    pub fn proposed_rows(
        mut self,
        tokens: &[u32],
        vocab: usize,
        top_logprobs: Option<usize>,
    ) -> Result<Vec<RowParameters>> {
        let mut ignored = false;
        let mut rows = Vec::with_capacity(tokens.len() + 1);
        for position in 0..=tokens.len() {
            let mask = if !ignored && self.constrained() {
                match self.gpu_mask() {
                    Ok(mask) => mask,
                    Err(error) => {
                        rows.push(RowParameters {
                            mask: None,
                            top_logprobs: None,
                            error: Some(error),
                        });
                        ignored = true;
                        continue;
                    }
                }
            } else {
                None
            };
            if let Some(mask) = &mask {
                let tail = vocab % 32;
                if !(mask.iter().take(vocab / 32).any(|&b| b != 0)
                    || (tail != 0
                        && mask
                            .get(vocab / 32)
                            .is_some_and(|b| b & ((1u32 << tail) - 1) != 0)))
                {
                    rows.push(RowParameters {
                        mask: None,
                        top_logprobs: None,
                        error: Some("Grammar permits no tokens".into()),
                    });
                    ignored = true;
                    continue;
                }
            }
            let allowed = tokens.get(position).is_none_or(|&id| {
                mask.as_ref().is_none_or(|m| {
                    m.get(id as usize / 32)
                        .is_some_and(|b| b & (1 << (id % 32)) != 0)
                })
            });
            rows.push(RowParameters {
                mask: mask.map(Into::into),
                top_logprobs: if ignored { None } else { top_logprobs },
                error: None,
            });
            if let Some(&token) = tokens.get(position)
                && !ignored
            {
                if !allowed || self.stopped() || self.consume(token).is_err() {
                    ignored = true;
                } else {
                    ignored = self.stopped();
                }
            }
        }
        Ok(rows)
    }

    pub fn consume(&mut self, token: u32) -> Result<()> {
        if let Some(c) = self.constraint.as_mut()
            && let Err(error) = c.consume(token)
        {
            self.fail(error.clone());
            return Err(error);
        }
        if self.eos_tokens.contains(&token) {
            self.eos_hit = true;
        }
        Ok(())
    }
    /// Commit device-selected tokens only while no mask is required. A control
    /// transition ends this packet; its remaining model writes are rolled back.
    pub fn consume_unconstrained_prefix(&mut self, tokens: &[u32]) -> Result<usize> {
        let mut count = 0;
        for &token in tokens {
            if self.constrained() || self.stopped() {
                break;
            }
            self.consume(token)?;
            count += 1;
        }
        Ok(count)
    }
    pub fn commit(&mut self, token: u32, law: Law) -> Result<()> {
        self.consume(token)?;
        if let Some(reporting) = law.reporting {
            self.records.push(reporting.record(token));
        }
        Ok(())
    }
    pub fn commit_device(&mut self, token: u32, report: Option<TokenLogprob>) -> Result<()> {
        if report.as_ref().is_some_and(|r| {
            r.token != token
                || !r.logprob.is_finite()
                || r.logprob > 0.0
                || r.top.len() > 20
                || r.top.iter().any(|v| !v.1.is_finite() || v.1 > 0.0)
        }) {
            return Err("Invalid device probability record".into());
        }
        self.consume(token)?;
        if let Some(report) = report {
            self.records.push(report);
        }
        Ok(())
    }
}

/// Both p and q use the same grammar at the accepted prefix. Later verification
/// rows are discarded on rejection or grammar termination, including their
/// parser changes and probability records.
pub fn verify(
    proposals: &[crate::mtp::Proposal],
    logits: &[f32],
    history: &[u32],
    options: &Options,
    decoder: &mut Decoder,
    step: usize,
    vocab: usize,
) -> Result<Vec<u32>> {
    options.validate()?;
    verify_validated(proposals, logits, history, options, decoder, step, vocab)
}

fn verify_step(
    p: &Distribution,
    proposal: Option<&crate::mtp::Proposal>,
    seed: u64,
    step: usize,
) -> Result<(u32, bool)> {
    if let Some(q) = proposal {
        let qx = q.distribution.probability(q.token);
        if qx <= 0.0 {
            return Err("Proposal outside constrained draft distribution".into());
        }
        if counter_uniform(seed, 0x4d54_5002, step as u64) < (p.probability(q.token) / qx).min(1.0)
        {
            Ok((q.token, false))
        } else {
            Ok((
                p.residual(&q.distribution)?.draw(counter_uniform(
                    seed,
                    0x4d54_5003,
                    step as u64,
                ))?,
                true,
            ))
        }
    } else {
        Ok((p.draw(counter_uniform(seed, 0, step as u64))?, false))
    }
}

pub fn verify_distributions(
    proposals: &[crate::mtp::Proposal],
    targets: &[Distribution],
    options: &Options,
    decoder: &mut Decoder,
    step: usize,
) -> Result<Vec<u32>> {
    if targets.len() < proposals.len() + 1 {
        return Err("Incomplete GPU verification distributions".into());
    }
    let mut committed = Vec::with_capacity(proposals.len() + 1);
    for (i, p) in targets.iter().take(proposals.len() + 1).enumerate() {
        let (token, rejected) = verify_step(p, proposals.get(i), options.seed, step + i)?;
        decoder.consume(token)?;
        committed.push(token);
        if rejected || decoder.stopped() {
            break;
        }
    }
    Ok(committed)
}

pub fn verify_validated(
    proposals: &[crate::mtp::Proposal],
    logits: &[f32],
    history: &[u32],
    options: &Options,
    decoder: &mut Decoder,
    step: usize,
    vocab: usize,
) -> Result<Vec<u32>> {
    if vocab == 0 || logits.len() < (proposals.len() + 1) * vocab {
        return Err("Invalid constrained verification logits".into());
    }
    let mut history = history.to_vec();
    let mut committed = vec![];
    for i in 0..=proposals.len() {
        let law = decoder.law_validated(&logits[i * vocab..(i + 1) * vocab], &history, options)?;
        let (token, rejected) =
            verify_step(&law.distribution, proposals.get(i), options.seed, step + i)?;
        decoder.commit(token, law)?;
        committed.push(token);
        history.push(token);
        if rejected || decoder.stopped() {
            break;
        }
    }
    Ok(committed)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn device_prefix_stops_before_a_new_masked_phase() {
        #[derive(Clone)]
        struct Phase(usize);
        impl Constraint for Phase {
            fn fork(&self) -> Box<dyn Constraint> {
                Box::new(self.clone())
            }
            fn needs_mask(&self) -> bool {
                self.0 == 0
            }
            fn mask(&mut self) -> Result<Vec<u32>> {
                Ok(vec![1])
            }
            fn consume(&mut self, _: u32) -> Result<()> {
                self.0 -= 1;
                Ok(())
            }
            fn finished(&self) -> bool {
                false
            }
        }
        let mut decoder = Decoder::default();
        decoder.set_constraint(Box::new(Phase(1)));
        assert_eq!(decoder.consume_unconstrained_prefix(&[2, 3, 4]).unwrap(), 1);
        assert!(decoder.constrained());
        assert_eq!(decoder.consume_unconstrained_prefix(&[3]).unwrap(), 0);
    }
    #[test]
    fn gpu_greedy_respects_masks_singletons_and_vocabulary_tail() {
        #[derive(Clone)]
        struct Fixed(Vec<u32>);
        impl Constraint for Fixed {
            fn fork(&self) -> Box<dyn Constraint> {
                Box::new(self.clone())
            }
            fn mask(&mut self) -> Result<Vec<u32>> {
                Ok(self.0.clone())
            }
            fn consume(&mut self, _: u32) -> Result<()> {
                Ok(())
            }
            fn finished(&self) -> bool {
                false
            }
        }
        for (mask, selected, expected) in [
            (vec![3], 0, Some(0)),
            (vec![3], 2, None),
            (vec![2], 0, Some(1)),
            (vec![0, u32::MAX], 0, Some(32)),
        ] {
            let mut decoder = Decoder::default();
            decoder.set_constraint(Box::new(Fixed(mask)));
            assert_eq!(decoder.greedy_candidate(selected, 33).unwrap(), expected);
        }
        let mut decoder = Decoder::default();
        decoder.set_constraint(Box::new(Fixed(vec![0])));
        assert!(decoder.greedy_candidate(0, 3).is_err());
        assert!(decoder.finished() && decoder.failure().is_some());
        let mut decoder = Decoder::default();
        assert_eq!(decoder.greedy_candidate(1, 3).unwrap(), Some(1));
        assert!(decoder.greedy_candidate(3, 3).is_err());
        assert!(decoder.failure().is_none());
    }
    #[derive(Clone)]
    struct Alternating(usize);
    impl Constraint for Alternating {
        fn fork(&self) -> Box<dyn Constraint> {
            Box::new(self.clone())
        }
        fn mask(&mut self) -> Result<Vec<u32>> {
            Ok(vec![1 << (self.0 % 2)])
        }
        fn consume(&mut self, t: u32) -> Result<()> {
            if t as usize != self.0 % 2 {
                return Err("Invalid grammar transition".into());
            }
            self.0 += 1;
            Ok(())
        }
        fn finished(&self) -> bool {
            self.0 == 3
        }
    }
    #[test]
    fn target_and_draft_masks_rejection_and_records_are_private() {
        let mut live = Decoder::default();
        live.set_constraint(Box::new(Alternating(0)));
        let mut draft = live.fork();
        let opt = Options {
            temperature: 0.0,
            top_logprobs: Some(2),
            ..Default::default()
        };
        let mut proposals = vec![];
        for t in [0, 1] {
            let law = draft.law(&[1., 9.], &[], &opt).unwrap();
            draft.consume(t).unwrap();
            proposals.push(crate::mtp::Proposal {
                token: t,
                distribution: law.distribution,
            });
        }
        let logits = [1., 9., 9., 1., 1., 9.];
        assert_eq!(
            verify(&proposals, &logits, &[], &opt, &mut live, 0, 2).unwrap(),
            [0, 1, 0]
        );
        assert!(live.finished());
        let records = live.take_records();
        assert_eq!(records.len(), 3);
        assert!(records.iter().all(|r| r.top.len() == 1 && r.logprob == 0.0));
        assert!(!draft.finished());
        let opt = Options {
            temperature: 0.0,
            top_logprobs: Some(2),
            ..Default::default()
        };
        let q = Distribution::from_logits(&[9., 1.], &[], &opt).unwrap();
        let mut live = Decoder::default();
        assert_eq!(
            verify(
                &[crate::mtp::Proposal {
                    token: 0,
                    distribution: q
                }],
                &[1., 9., f32::NAN, f32::NAN],
                &[],
                &opt,
                &mut live,
                0,
                2
            )
            .unwrap(),
            [1]
        );
        assert_eq!(live.take_records().len(), 1);
    }
    #[test]
    fn greedy_reports_target_softmax_and_bias_changes_selection() {
        let mut decoder = Decoder::default();
        let opt = Options {
            temperature: 0.0,
            top_logprobs: Some(2),
            logit_bias: [(0, 10.)].into(),
            ..Default::default()
        };
        let law = decoder.law(&[1., 2.], &[], &opt).unwrap();
        assert_eq!(law.distribution.draw(0.5).unwrap(), 0);
        decoder.commit(0, law).unwrap();
        let report = decoder.take_records().remove(0);
        assert!((report.logprob - (1.0 / (1.0 + (-9f64).exp())).ln()).abs() < 1e-12);
        assert_eq!(report.top.len(), 2);
    }
    #[test]
    fn impossible_grammar_is_request_failure_but_invalid_logits_remain_engine_failure() {
        struct Empty;
        impl Constraint for Empty {
            fn fork(&self) -> Box<dyn Constraint> {
                Box::new(Self)
            }
            fn mask(&mut self) -> Result<Vec<u32>> {
                Ok(vec![0])
            }
            fn consume(&mut self, _: u32) -> Result<()> {
                unreachable!()
            }
            fn finished(&self) -> bool {
                false
            }
        }
        let mut decoder = Decoder::default();
        decoder.set_constraint(Box::new(Empty));
        assert!(decoder.law(&[1., 2.], &[], &Options::default()).is_err());
        assert!(decoder.failure().is_some() && decoder.finished());
        let mut decoder = Decoder::default();
        assert!(decoder.law(&[f32::NAN], &[], &Options::default()).is_err());
        assert!(decoder.failure().is_none());
        let mut decoder = Decoder::default();
        let overflow = Options {
            repetition_penalty: f64::MAX,
            ..Default::default()
        };
        assert_eq!(
            decoder
                .law_validated(&[-2.0, 1.0], &[0], &overflow)
                .err()
                .as_deref(),
            Some("Nonfinite processed sampling logits")
        );
        assert_eq!(
            decoder.failure(),
            Some("Nonfinite processed sampling logits")
        );
        assert!(decoder.finished());
    }
    #[test]
    fn eos_halts_speculative_verification_without_marking_constraint_finished() {
        let opt = Options {
            temperature: 0.0,
            top_logprobs: Some(1),
            ..Default::default()
        };
        let dist_for = |winner: usize| {
            let mut logits = [0.0f32; 4];
            logits[winner] = 10.0;
            Distribution::from_logits(&logits, &[], &opt).unwrap()
        };
        let proposals = [
            crate::mtp::Proposal {
                token: 1,
                distribution: dist_for(1),
            },
            crate::mtp::Proposal {
                token: 2,
                distribution: dist_for(2),
            },
            crate::mtp::Proposal {
                token: 3,
                distribution: dist_for(3),
            },
        ];
        // Target matches every draft, including post-EOS token 3 and NaN tail.
        let mut live = Decoder::default();
        live.set_eos_tokens(vec![2]);
        let committed = verify(
            &proposals,
            &[
                0.,
                10.,
                0.,
                0., // row 0 -> 1 (matches draft[0])
                0.,
                0.,
                10.,
                0., // row 1 -> 2 (EOS, matches draft[1])
                f32::NAN,
                f32::NAN,
                f32::NAN,
                f32::NAN, // row 2 must never be read
                f32::NAN,
                f32::NAN,
                f32::NAN,
                f32::NAN, // row 3 must never be read
            ],
            &[],
            &opt,
            &mut live,
            0,
            4,
        )
        .unwrap();
        assert_eq!(committed, [1, 2]);
        assert!(live.stopped());
        assert!(!live.finished());
        assert_eq!(live.take_records().len(), 2);

        // `verify_distributions` stops at EOS as well.
        let mut live = Decoder::default();
        live.set_eos_tokens(vec![2]);
        let targets = [dist_for(1), dist_for(2), dist_for(3), dist_for(0)];
        let committed = verify_distributions(&proposals, &targets, &opt, &mut live, 0).unwrap();
        assert_eq!(committed, [1, 2]);
        assert!(live.stopped());
        assert!(!live.finished());

        // `consume_unconstrained_prefix` stops right after committing EOS.
        let mut live = Decoder::default();
        live.set_eos_tokens(vec![2]);
        assert_eq!(live.consume_unconstrained_prefix(&[1, 2, 3]).unwrap(), 2);
        assert!(live.stopped());
        assert!(!live.finished());
        assert_eq!(live.consume_unconstrained_prefix(&[3]).unwrap(), 0);

        // `proposed_rows` leaves post-EOS speculative rows unmasked / unreported.
        let mut fork = Decoder::default();
        fork.set_eos_tokens(vec![2]);
        let rows = fork.proposed_rows(&[1, 2, 3], 4, Some(2)).unwrap();
        assert_eq!(rows.len(), 4);
        assert_eq!(rows[0].top_logprobs, Some(2));
        assert_eq!(rows[1].top_logprobs, Some(2));
        assert_eq!(rows[2].top_logprobs, None);
        assert_eq!(rows[3].top_logprobs, None);
    }
}
