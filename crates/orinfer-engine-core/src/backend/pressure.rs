//! Shared memory-pressure reclamation loop across CUDA and Ascend runtimes.
use crate::artifact::Result;

/// Reclaimable memory budget consulted before request admission, snapshot saves,
/// or workspace growth.
pub trait Pressure<R: Copy> {
    fn fits(&mut self, requirement: R) -> Result<bool>;
    fn evict_prefix(&mut self) -> Result<bool>;
    fn evict_program(&mut self) -> Result<bool>;
}

pub fn reclaim_one<R: Copy>(cache: &mut impl Pressure<R>) -> Result<bool> {
    Ok(cache.evict_prefix()? || cache.evict_program()?)
}

/// Repeatedly evict cached prefixes and then cached programs/graphs until the
/// requirement fits or no reclaimable entries remain.
pub fn ensure_budget<R: Copy>(cache: &mut impl Pressure<R>, requirement: R) -> Result<bool> {
    while !cache.fits(requirement)? {
        if !reclaim_one(cache)? {
            // A reclaim attempt can also fence and release completed tickets.
            return cache.fits(requirement);
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockPressure {
        free: usize,
        prefixes: Vec<usize>,
        programs: Vec<usize>,
    }

    impl Pressure<usize> for MockPressure {
        fn fits(&mut self, requirement: usize) -> Result<bool> {
            Ok(self.free >= requirement)
        }
        fn evict_prefix(&mut self) -> Result<bool> {
            let Some(bytes) = self.prefixes.pop() else {
                return Ok(false);
            };
            self.free += bytes;
            Ok(true)
        }
        fn evict_program(&mut self) -> Result<bool> {
            let Some(bytes) = self.programs.pop() else {
                return Ok(false);
            };
            self.free += bytes;
            Ok(true)
        }
    }

    #[test]
    fn ensure_budget_evicts_prefixes_before_programs_and_stops_when_satisfied() {
        let mut p = MockPressure {
            free: 100,
            prefixes: vec![40, 30],
            programs: vec![200],
        };
        assert!(ensure_budget(&mut p, 160).unwrap());
        assert_eq!(p.free, 170);
        assert!(p.prefixes.is_empty());
        assert_eq!(p.programs, vec![200]);

        assert!(ensure_budget(&mut p, 300).unwrap());
        assert_eq!(p.free, 370);
        assert!(p.programs.is_empty());

        assert!(!ensure_budget(&mut p, 400).unwrap());
    }
}
