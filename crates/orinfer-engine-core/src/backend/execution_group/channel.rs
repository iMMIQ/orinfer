//! Fail-closed, ordered replies with an owner-thread wakeup and one deadline.
use crate::{artifact::Result, error::EngineError};
use std::{
    cell::{Cell, RefCell},
    sync::mpsc,
    thread::{self, Thread},
    time::{Duration, Instant},
};

pub type Response<R> = std::result::Result<R, EngineError>;
pub type Envelope<R> = std::result::Result<(R, bool), EngineError>;

pub fn command_timeout(raw: Option<&str>) -> Result<Duration> {
    let millis = raw
        .unwrap_or("30000")
        .parse::<u64>()
        .ok()
        .filter(|n| (1..=1_800_000).contains(n))
        .ok_or("ORINFER_A2_COMMAND_TIMEOUT_MS must be within 1..1800000")?;
    Ok(Duration::from_millis(millis))
}

pub fn heavy_command_timeout(raw: Option<&str>, base: Duration) -> Result<Duration> {
    if let Some(raw) = raw {
        let millis = raw
            .parse::<u64>()
            .ok()
            .filter(|n| (1..=1_800_000).contains(n))
            .ok_or("ORINFER_A2_HEAVY_COMMAND_TIMEOUT_MS must be within 1..1800000")?;
        return Ok(Duration::from_millis(millis).max(base));
    }
    Ok(base
        .saturating_mul(4)
        .clamp(Duration::from_secs(120), Duration::from_secs(1800)))
}

pub struct Peer<C, R> {
    pub send: mpsc::Sender<C>,
    pub receive: mpsc::Receiver<Envelope<R>>,
}

pub struct Replies<R> {
    send: Option<mpsc::Sender<Envelope<R>>>,
    owner: Thread,
}

impl<R> Replies<R> {
    pub fn send(
        &self,
        value: Response<R>,
    ) -> std::result::Result<(), mpsc::SendError<Envelope<R>>> {
        self.send_evicted(value, false)
    }

    pub fn send_evicted(
        &self,
        value: Response<R>,
        programs_evicted: bool,
    ) -> std::result::Result<(), mpsc::SendError<Envelope<R>>> {
        let result = self
            .send
            .as_ref()
            .unwrap()
            .send(value.map(|reply| (reply, programs_evicted)));
        self.owner.unpark();
        result
    }
}

impl<R> Drop for Replies<R> {
    fn drop(&mut self) {
        // A panic/disconnect must also wake the owner waiting on another rank.
        // Disconnect before waking: otherwise the owner can observe Empty and
        // park again before the sender field is automatically dropped.
        drop(self.send.take());
        self.owner.unpark();
    }
}

pub fn reply_channel<R>() -> (Replies<R>, mpsc::Receiver<Envelope<R>>) {
    let (send, receive) = mpsc::channel();
    (
        Replies {
            send: Some(send),
            owner: thread::current(),
        },
        receive,
    )
}

pub struct Transport<C, R> {
    peers: Vec<Peer<C, R>>,
    failure: RefCell<Option<EngineError>>,
    programs_evicted: Cell<bool>,
    timeout: Duration,
    heavy_timeout: Duration,
}

impl<C: Clone, R> Transport<C, R> {
    pub fn new(timeout: Duration) -> Self {
        Self::with_heavy_timeout(
            timeout,
            timeout
                .saturating_mul(4)
                .clamp(timeout, Duration::from_secs(1800)),
        )
    }

    pub fn with_heavy_timeout(timeout: Duration, heavy_timeout: Duration) -> Self {
        Self {
            peers: vec![],
            failure: RefCell::new(None),
            programs_evicted: Cell::new(false),
            timeout,
            heavy_timeout: heavy_timeout.max(timeout),
        }
    }

    pub fn take_programs_evicted(&self) -> bool {
        self.programs_evicted.replace(false)
    }

    pub fn has_failed(&self) -> bool {
        self.failure.borrow().is_some()
    }

    pub fn push(&mut self, peer: Peer<C, R>) {
        self.peers.push(peer);
    }

    pub fn iter(&self) -> std::slice::Iter<'_, Peer<C, R>> {
        self.peers.iter()
    }

    fn fail(&self, error: EngineError) -> String {
        let mut failure = self.failure.borrow_mut();
        crate::error::forward(failure.get_or_insert(error).clone())
    }

    fn broken(&self, message: String) -> String {
        self.fail(EngineError::take(message, true))
    }

    pub fn send(&self, command: C) -> Result<()> {
        if let Some(error) = self.failure.borrow().as_ref() {
            return Err(crate::error::forward(error.clone()));
        }
        for (rank, peer) in self.peers.iter().enumerate() {
            if peer.send.send(command.clone()).is_err() {
                return Err(self.broken(format!("A2 rank {rank} command channel disconnected")));
            }
        }
        Ok(())
    }

    pub fn exchange(&self, command: C) -> Result<Vec<R>> {
        self.send(command)?;
        self.receive(self.timeout)
    }

    pub fn exchange_heavy(&self, command: C) -> Result<Vec<R>> {
        self.send(command)?;
        self.receive(self.heavy_timeout)
    }

    pub fn collect(&self) -> Result<Vec<R>> {
        self.receive(self.timeout)
    }

    pub fn receive(&self, timeout: Duration) -> Result<Vec<R>> {
        if let Some(error) = self.failure.borrow().as_ref() {
            return Err(crate::error::forward(error.clone()));
        }
        let deadline = Instant::now() + timeout;
        let mut replies: Vec<_> = (0..self.peers.len()).map(|_| None).collect();
        let mut remaining = self.peers.len();
        while remaining != 0 {
            for (rank, (peer, slot)) in self.peers.iter().zip(&mut replies).enumerate() {
                if slot.is_some() {
                    continue;
                }
                match peer.receive.try_recv() {
                    Ok(Ok((reply, evicted))) => {
                        if evicted {
                            self.programs_evicted.set(true);
                        }
                        *slot = Some(reply);
                        remaining -= 1;
                    }
                    Ok(Err(error)) => return Err(self.fail(error)),
                    Err(mpsc::TryRecvError::Disconnected) => {
                        return Err(
                            self.broken(format!("A2 rank {rank} reply channel disconnected"))
                        );
                    }
                    Err(mpsc::TryRecvError::Empty) => {}
                }
            }
            if remaining == 0 {
                break;
            }
            let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                return Err(self.broken(format!(
                    "A2 worker reply deadline exceeded ({remaining} ranks pending)"
                )));
            };
            // A notification arriving between the scan and park is retained.
            thread::park_timeout(left);
        }
        Ok(replies.into_iter().map(Option::unwrap).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorKind;

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum TestCmd {
        Reclaim,
        Reset,
    }

    #[derive(Debug, PartialEq, Eq)]
    enum TestReply {
        Capacity(bool),
        Ready,
    }

    #[test]
    fn command_deadline_is_bounded_and_configurable() {
        assert_eq!(command_timeout(None).unwrap(), Duration::from_secs(30));
        assert_eq!(
            command_timeout(Some("60000")).unwrap(),
            Duration::from_secs(60)
        );
        assert_eq!(
            heavy_command_timeout(None, Duration::from_secs(30)).unwrap(),
            Duration::from_secs(120)
        );
        assert_eq!(
            heavy_command_timeout(Some("15000"), Duration::from_secs(30)).unwrap(),
            Duration::from_secs(30)
        );
        assert_eq!(
            heavy_command_timeout(Some("240000"), Duration::from_secs(30)).unwrap(),
            Duration::from_secs(240)
        );
        for bad in ["0", "-1", "1800001", "x"] {
            assert!(command_timeout(Some(bad)).is_err());
            assert!(heavy_command_timeout(Some(bad), Duration::from_secs(30)).is_err());
        }
    }

    #[test]
    fn later_rank_failure_wakes_owner_preserves_device_code_and_retires_team() {
        for code in [507015, 207001] {
            thread::scope(|scope| {
                let mut transport = Transport::<TestCmd, TestReply>::new(Duration::from_secs(2));
                let (release, gate) = mpsc::channel();
                let (send, commands) = mpsc::channel();
                let (reply, receive) = reply_channel();
                transport.push(Peer { send, receive });
                let delayed = scope.spawn(move || {
                    assert_eq!(commands.recv().unwrap(), TestCmd::Reclaim);
                    gate.recv_timeout(Duration::from_secs(5)).unwrap();
                    reply.send(Ok(TestReply::Capacity(true))).unwrap();
                    assert!(matches!(
                        commands.try_recv(),
                        Err(mpsc::TryRecvError::Empty)
                    ));
                });
                let (send, commands) = mpsc::channel();
                let (reply, receive) = reply_channel();
                transport.push(Peer { send, receive });
                scope.spawn(move || {
                    assert_eq!(commands.recv().unwrap(), TestCmd::Reclaim);
                    crate::error::record_ascend(code);
                    reply
                        .send(Err(EngineError::take("rank failure".into(), true)))
                        .unwrap();
                });
                let message = transport.exchange(TestCmd::Reclaim).err().unwrap();
                let error = EngineError::take(message, false);
                assert_eq!(error.ascend_code, Some(code));
                assert!(error.is_fatal());
                assert!(transport.exchange(TestCmd::Reset).is_err());
                assert!(EngineError::take("retired".into(), false).is_fatal());
                release.send(()).unwrap();
                delayed.join().unwrap();
            });
        }
    }

    #[test]
    fn expired_reply_deadline_discards_late_replies_and_never_resends() {
        let mut transport = Transport::<TestCmd, TestReply>::new(Duration::from_millis(2));
        let (send, commands) = mpsc::channel();
        let (reply, receive) = reply_channel();
        transport.push(Peer { send, receive });
        let error = transport.exchange(TestCmd::Reclaim).err().unwrap();
        assert_eq!(EngineError::take(error, false).kind, ErrorKind::Invariant);
        reply.send(Ok(TestReply::Capacity(true))).unwrap();
        assert!(transport.exchange(TestCmd::Reclaim).is_err());
        assert!(EngineError::take("retired".into(), false).is_fatal());
        assert_eq!(commands.try_recv().unwrap(), TestCmd::Reclaim);
        assert!(matches!(
            commands.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));
    }

    #[test]
    fn panic_on_a_later_rank_is_fatal_even_while_an_earlier_rank_is_pending() {
        thread::scope(|scope| {
            let mut transport = Transport::<TestCmd, TestReply>::new(Duration::from_secs(2));
            let (send, _commands) = mpsc::channel();
            let (_reply, receive) = reply_channel();
            transport.push(Peer { send, receive });
            let (send, commands) = mpsc::channel();
            let (reply, receive) = reply_channel();
            transport.push(Peer { send, receive });
            let worker = scope.spawn(move || {
                let _reply = reply;
                commands.recv().unwrap();
                panic!("rank panic");
            });
            let error = transport.exchange(TestCmd::Reclaim).err().unwrap();
            assert!(error.contains("rank 1"));
            assert!(EngineError::take(error, false).is_fatal());
            assert!(worker.join().is_err());
        });
    }

    #[test]
    fn worker_program_eviction_flag_propagates_across_ranks_until_consumed() {
        std::thread::scope(|scope| {
            let mut transport = Transport::<TestCmd, TestReply>::new(Duration::from_secs(2));
            for evicted in [false, true] {
                let (send, commands) = mpsc::channel();
                let (reply, receive) = reply_channel();
                transport.push(Peer { send, receive });
                scope.spawn(move || {
                    assert_eq!(commands.recv().unwrap(), TestCmd::Reset);
                    reply.send_evicted(Ok(TestReply::Ready), evicted).unwrap();
                    assert_eq!(commands.recv().unwrap(), TestCmd::Reset);
                    reply.send_evicted(Ok(TestReply::Ready), false).unwrap();
                });
            }
            assert!(!transport.take_programs_evicted());
            transport.exchange(TestCmd::Reset).unwrap();
            // Flag stays sticky across subsequent clean replies until consumed.
            transport.exchange(TestCmd::Reset).unwrap();
            assert!(transport.take_programs_evicted());
            assert!(!transport.take_programs_evicted());
        });
    }
}
