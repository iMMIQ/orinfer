//! Backend-agnostic single-rank and multi-rank execution group coordination.
//!
//! A single-rank (`TP = 1`) group executes inline on the calling thread with zero
//! channel overhead. A multi-rank (`TP > 1`) group broadcasts ordered commands to
//! thread-affine rank workers via a fail-closed `Transport`.
pub mod affinity;
pub mod channel;
pub mod host_release;
pub mod preparation;

use crate::artifact::Result;
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheState {
    Missing,
    Direct { uses: u8, consecutive: u8 },
    Graph,
}

/// Synchronous rank executor invoked either inline (TP=1) or inside an owned worker thread (TP>1).
pub trait RankWorker<C, R> {
    fn execute(&mut self, command: C) -> Result<R>;
}

/// Unified single-device and multi-rank TP command dispatch.
pub enum ExecutionGroup<C, R, W> {
    Inline { worker: W, programs_evicted: bool },
    Multi { transport: channel::Transport<C, R> },
}

impl<C: Clone, R, W: RankWorker<C, R>> ExecutionGroup<C, R, W> {
    pub fn inline(worker: W) -> Self {
        Self::Inline {
            worker,
            programs_evicted: false,
        }
    }

    pub fn multi(transport: channel::Transport<C, R>) -> Self {
        Self::Multi { transport }
    }

    pub fn ranks(&self) -> usize {
        match self {
            Self::Inline { .. } => 1,
            Self::Multi { transport } => transport.iter().len(),
        }
    }

    pub fn exchange(&mut self, command: C) -> Result<Vec<R>> {
        match self {
            Self::Inline { worker, .. } => Ok(vec![worker.execute(command)?]),
            Self::Multi { transport } => transport.exchange(command),
        }
    }

    pub fn exchange_heavy(&mut self, command: C) -> Result<Vec<R>> {
        match self {
            Self::Inline { worker, .. } => Ok(vec![worker.execute(command)?]),
            Self::Multi { transport } => transport.exchange_heavy(command),
        }
    }

    pub fn take_programs_evicted(&mut self) -> bool {
        match self {
            Self::Inline {
                programs_evicted, ..
            } => std::mem::take(programs_evicted),
            Self::Multi { transport } => transport.take_programs_evicted(),
        }
    }

    pub fn mark_inline_evicted(&mut self) {
        if let Self::Inline {
            programs_evicted, ..
        } = self
        {
            *programs_evicted = true;
        }
    }

    pub fn has_failed(&self) -> bool {
        match self {
            Self::Inline { .. } => false,
            Self::Multi { transport } => transport.has_failed(),
        }
    }

    pub fn receive_with_timeout(&self, timeout: Duration) -> Result<Vec<R>> {
        match self {
            Self::Inline { .. } => Err("Inline execution group has no deferred replies".into()),
            Self::Multi { transport } => transport.receive(timeout),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    struct EchoWorker(usize);
    impl RankWorker<usize, usize> for EchoWorker {
        fn execute(&mut self, command: usize) -> Result<usize> {
            Ok(command + self.0)
        }
    }

    #[test]
    fn inline_and_multi_rank_groups_share_one_exchange_contract() {
        let mut single = ExecutionGroup::inline(EchoWorker(10));
        assert_eq!(single.ranks(), 1);
        assert_eq!(single.exchange(5).unwrap(), vec![15]);
        assert!(!single.take_programs_evicted());
        single.mark_inline_evicted();
        assert!(single.take_programs_evicted());
        assert!(!single.take_programs_evicted());

        std::thread::scope(|scope| {
            let mut transport = channel::Transport::<usize, usize>::new(Duration::from_secs(2));
            for rank in 0..2 {
                let (send, rx) = mpsc::channel();
                let (reply, receive) = channel::reply_channel();
                transport.push(channel::Peer { send, receive });
                scope.spawn(move || {
                    let mut worker = EchoWorker(rank * 10);
                    let cmd = rx.recv().unwrap();
                    let out = worker.execute(cmd).unwrap();
                    reply.send_evicted(Ok(out), rank == 1).unwrap();
                });
            }
            let mut group = ExecutionGroup::<usize, usize, EchoWorker>::multi(transport);
            assert_eq!(group.ranks(), 2);
            assert_eq!(group.exchange(5).unwrap(), vec![5, 15]);
            assert!(group.take_programs_evicted());
        });
    }
}
