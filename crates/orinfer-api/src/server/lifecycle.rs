use std::sync::{
    Mutex,
    atomic::{AtomicU8, Ordering},
};

#[derive(Default)]
pub(crate) struct Lifecycle {
    phase: AtomicU8,
    failure: Mutex<Option<orinfer_engine::error::EngineError>>,
    failed: tokio::sync::Notify,
}
impl Lifecycle {
    pub fn supervise(&self, work: impl FnOnce()) -> std::thread::Result<()> {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work));
        if outcome.is_err() {
            self.fail(orinfer_engine::error::EngineError::take(
                "GPU worker panicked".into(),
                true,
            ));
        }
        outcome
    }

    pub fn ready(&self) {
        let _ = self
            .phase
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire);
    }
    pub fn drain(&self) {
        let _ = self
            .phase
            .compare_exchange(1, 2, Ordering::AcqRel, Ordering::Acquire);
    }
    pub fn fail(&self, failure: orinfer_engine::error::EngineError) {
        if let Ok(mut value) = self.failure.lock() {
            if value.is_some() {
                return;
            }
            eprintln!("GPU worker failed: {failure:?}");
            *value = Some(failure);
            self.phase.store(3, Ordering::Release);
        } else {
            self.phase.store(3, Ordering::Release);
        }
        self.failed.notify_waiters();
    }
    pub async fn failed(&self) {
        loop {
            let notified = self.failed.notified();
            tokio::pin!(notified);
            // Register the waiter before loading `phase` so a concurrent
            // `fail()` calling `notify_waiters()` cannot lose this wakeup.
            notified.as_mut().enable();
            if self.phase.load(Ordering::Acquire) == 3 {
                return;
            }
            notified.await;
        }
    }
    pub fn is_ready(&self) -> bool {
        self.phase.load(Ordering::Acquire) == 1
    }
    pub fn is_draining(&self) -> bool {
        self.phase.load(Ordering::Acquire) == 2
    }
    pub fn is_failed(&self) -> bool {
        self.phase.load(Ordering::Acquire) == 3
    }
    pub fn name(&self) -> &'static str {
        match self.phase.load(Ordering::Acquire) {
            0 => "starting",
            1 => "ready",
            2 => "draining",
            _ => "failed",
        }
    }
    pub fn failure(&self) -> Option<orinfer_engine::error::EngineError> {
        self.failure.lock().ok().and_then(|v| v.clone())
    }
}

pub(crate) async fn shutdown_signal() {
    #[cfg(unix)]
    {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut term) => {
                tokio::select! { _ = tokio::signal::ctrl_c() => {}, _ = term.recv() => {} }
            }
            Err(_) => {
                let _ = tokio::signal::ctrl_c().await;
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn worker_panic_immediately_invalidates_readiness() {
        let state = Lifecycle::default();
        state.ready();
        assert!(
            state
                .supervise(|| panic!("simulated worker failure"))
                .is_err()
        );
        assert!(!state.is_ready());
        assert_eq!(state.name(), "failed");
    }
    #[test]
    fn failure_cannot_be_overwritten_by_ready_or_shutdown() {
        let state = Lifecycle::default();
        assert!(!state.is_ready());
        state.ready();
        assert!(state.is_ready());
        assert!(!state.is_draining());
        assert!(!state.is_failed());
        state.drain();
        assert!(!state.is_ready());
        assert!(state.is_draining());
        assert!(!state.is_failed());
        state.fail(orinfer_engine::error::EngineError::take(
            "panic".into(),
            true,
        ));
        assert!(state.is_failed());
        assert!(!state.is_draining());
        state.ready();
        state.drain();
        assert_eq!(state.name(), "failed");
        assert!(state.failure().is_some());
        state.fail(orinfer_engine::error::EngineError::take(
            "later cleanup failure".into(),
            true,
        ));
        assert_eq!(state.failure().unwrap().message, "panic");
    }
    #[tokio::test]
    async fn failed_notifier_wakes_waiters_and_returns_immediately_when_already_failed() {
        let state = std::sync::Arc::new(Lifecycle::default());
        state.ready();
        let waiter = std::sync::Arc::clone(&state);
        let task = tokio::spawn(async move {
            waiter.failed().await;
        });
        tokio::task::yield_now().await;
        state.fail(orinfer_engine::error::EngineError::take(
            "device fault".into(),
            true,
        ));
        tokio::time::timeout(std::time::Duration::from_secs(2), task)
            .await
            .unwrap()
            .unwrap();
        // Calling after failure must not block.
        tokio::time::timeout(std::time::Duration::from_secs(1), state.failed())
            .await
            .unwrap();
        // Polling once before `fail()` must register the waiter without losing a
        // synchronous wakeup occurring between the first poll and the second poll.
        let fresh = Lifecycle::default();
        fresh.ready();
        let fut = fresh.failed();
        tokio::pin!(fut);
        let waker = std::task::Waker::noop();
        let mut cx = std::task::Context::from_waker(waker);
        assert!(fut.as_mut().poll(&mut cx).is_pending());
        fresh.fail(orinfer_engine::error::EngineError::take(
            "synchronous fault".into(),
            true,
        ));
        assert!(fut.as_mut().poll(&mut cx).is_ready());
    }
}
