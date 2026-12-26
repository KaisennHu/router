//! Bounded FIFO waits before native P/D dispatch. The placement callback
//! owns the atomic selection and reservation. Waiters hold no worker slots.

use super::request_pool::{RequestHandle, RequestPool};
use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use parking_lot::Mutex;
use std::{
    future::Future,
    io::Write,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};
use tokio::time::Instant;

// Bound small requests independently of the encoded-input budget.
const MAX_WAITERS: usize = 1024;
const MAX_INPUT_BYTES: usize = 64 * 1024 * 1024;

pub(crate) enum Decision<T> {
    Ready(T),
    /// A healthy compatible pair exists, but has no room right now.
    Blocked,
    Unavailable,
}

#[derive(Clone, Copy, Debug, thiserror::Error, PartialEq, Eq)]
pub(crate) enum CapacityError {
    #[error("capacity_queue_full")]
    Full,
    #[error("capacity_queue_timeout")]
    Timeout,
}

impl IntoResponse for CapacityError {
    fn into_response(self) -> Response {
        metrics::counter!("vllm_router_capacity_rejected_total", "reason" => self.to_string())
            .increment(1);
        let message = match self {
            Self::Full => "Router capacity queue is full",
            Self::Timeout => "Router capacity wait timed out",
        };
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({"error": {
                "type": "overloaded_error", "code": self.to_string(), "message": message,
            }})),
        )
            .into_response()
    }
}

#[derive(Debug, Default)]
struct Waiting {
    pool: RequestPool<String, ()>,
    bytes: usize,
}

#[derive(Debug, Default)]
struct Inner {
    wait_budget: Duration,
    waiting: Mutex<Waiting>,
    has_waiters: AtomicBool,
}

#[derive(Debug, Clone)]
pub(crate) struct Capacity(Arc<Inner>);

impl Capacity {
    pub(crate) fn new(config: &crate::config::RouterConfig) -> Self {
        let seconds = config.queue_timeout_secs.min(config.request_timeout_secs);
        Self(Arc::new(Inner {
            wait_budget: Duration::from_secs(seconds),
            ..Default::default()
        }))
    }

    /// A release can affect several models. Only each FIFO head may compete.
    pub(crate) fn wake(&self) {
        if self.0.has_waiters.load(Ordering::Acquire) {
            self.0.waiting.lock().pool.notify_heads();
        }
    }

    /// The callback gets `true` once queued, even when a request joined a
    /// nonempty FIFO and had no fast attempt. Never hold the queue lock
    /// across placement, input sizing or a wait.
    pub(crate) async fn admit<T, F: Future<Output = Decision<T>>>(
        &self,
        model: &str,
        arrival: Instant,
        bytes: impl FnOnce() -> usize,
        mut attempt: impl FnMut(bool) -> F,
    ) -> Result<Option<T>, CapacityError> {
        // Uncontended placements take only the existing P/D ledger lock.
        let queued = self.0.has_waiters.load(Ordering::Acquire)
            && self.0.waiting.lock().pool.contains(model);
        if !queued {
            match attempt(false).await {
                Decision::Ready(value) => return Ok(Some(value)),
                Decision::Unavailable => return Ok(None),
                Decision::Blocked => {}
            }
        }
        let deadline = arrival
            .checked_add(self.0.wait_budget)
            .ok_or(CapacityError::Timeout)?;
        if Instant::now() >= deadline {
            return Err(CapacityError::Timeout);
        }
        // Avoid walking a large input when the queue is already full.
        if self.0.waiting.lock().pool.len() >= MAX_WAITERS {
            return Err(CapacityError::Full);
        }
        let bytes = bytes();
        let ticket = {
            let mut wait = self.0.waiting.lock();
            if wait.pool.len() >= MAX_WAITERS || bytes > MAX_INPUT_BYTES - wait.bytes {
                return Err(CapacityError::Full);
            }
            let handle = wait.pool.push(model.to_owned(), ());
            wait.bytes += bytes;
            self.0.has_waiters.store(true, Ordering::Release);
            Ticket {
                owner: &self.0,
                handle,
                bytes,
                queued: Instant::now(),
            }
        };
        metrics::gauge!("vllm_router_capacity_queue_requests").increment(1.0);
        metrics::gauge!("vllm_router_capacity_queue_bytes").increment(bytes as f64);

        // Recheck after registration to cover a release during input sizing.
        // Each ticket's Notify retains a later wake even before the first poll.
        loop {
            if Instant::now() >= deadline {
                return Err(CapacityError::Timeout);
            }
            let head = self.0.waiting.lock().pool.front(&ticket.handle).is_some();
            let check_at = if head {
                // A retry can await fresh worker metadata and cache prices.
                // Expiry must win if a refresh completes on the same tick.
                let decision = tokio::select! {
                    biased;
                    _ = tokio::time::sleep_until(deadline) => return Err(CapacityError::Timeout),
                    decision = attempt(true) => decision,
                };
                // Synchronous pricing or lock contention can cross the deadline
                // within one poll. Drop any reservation before dispatch in that case.
                if Instant::now() >= deadline {
                    return Err(CapacityError::Timeout);
                }
                match decision {
                    Decision::Ready(value) => return Ok(Some(value)),
                    Decision::Unavailable => return Ok(None),
                    Decision::Blocked => {}
                }
                // Health or membership can change without a load release.
                deadline.min(Instant::now() + Duration::from_millis(100))
            } else {
                deadline
            };
            let _ = tokio::time::timeout_at(check_at, ticket.handle.notified()).await;
        }
    }
}

/// Also removes the waiter when an in-flight admission future is dropped.
struct Ticket<'a> {
    owner: &'a Inner,
    handle: RequestHandle<String>,
    bytes: usize,
    queued: Instant,
}

impl Drop for Ticket<'_> {
    fn drop(&mut self) {
        let mut wait = self.owner.waiting.lock();
        let front = wait.pool.cancel(&self.handle);
        wait.bytes -= self.bytes;
        if wait.pool.is_empty() {
            self.owner.has_waiters.store(false, Ordering::Release);
        } else if front == Some(true) {
            wait.pool.notify_front(&self.handle.key);
        }
        drop(wait);
        metrics::gauge!("vllm_router_capacity_queue_requests").decrement(1.0);
        metrics::gauge!("vllm_router_capacity_queue_bytes").decrement(self.bytes as f64);
        metrics::histogram!("vllm_router_capacity_wait_seconds")
            .record(self.queued.elapsed().as_secs_f64());
    }
}

/// Count encoded input only on the blocked path, without allocating a second copy.
pub(crate) fn request_bytes(request: &serde_json::Value) -> usize {
    struct Size(usize);
    impl Write for Size {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 = self.0.saturating_add(bytes.len());
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut size = Size(0);
    serde_json::to_writer(&mut size, request).map_or(usize::MAX, |()| size.0)
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::config::RouterConfig;
    use futures::poll;

    #[tokio::test(start_paused = true)]
    async fn cancellation_hands_off_and_restores_the_input_budget() {
        let capacity = Capacity::new(&RouterConfig::default());
        let arrival = Instant::now();
        let mut first = Box::pin(capacity.admit(
            "m",
            arrival,
            || MAX_INPUT_BYTES - 1,
            |_| async { Decision::<()>::Blocked },
        ));
        assert!(poll!(&mut first).is_pending());
        let mut second = Box::pin(capacity.admit(
            "m",
            arrival,
            || 1,
            |queued| async move {
                assert!(queued);
                Decision::Ready(2)
            },
        ));
        assert!(poll!(&mut second).is_pending());
        assert_eq!(
            capacity
                .admit("m", arrival, || 1, |_| async { Decision::Ready(3) })
                .await,
            Err(CapacityError::Full)
        );
        // Another model remains eligible without even sizing the input.
        assert_eq!(
            capacity
                .admit(
                    "other",
                    arrival,
                    || unreachable!(),
                    |_| async { Decision::Ready(1) }
                )
                .await,
            Ok(Some(1))
        );
        drop(first);
        assert_eq!(second.await, Ok(Some(2)));
        let wait = capacity.0.waiting.lock();
        assert!(wait.pool.is_empty());
        assert_eq!(wait.bytes, 0);
    }

    #[tokio::test(start_paused = true)]
    async fn default_wait_survives_a_long_decode() {
        let capacity = Capacity::new(&RouterConfig::default());
        let arrival = Instant::now();
        let mut pending = Box::pin(capacity.admit(
            "m",
            arrival,
            || 1,
            |_| async {
                if arrival.elapsed() >= Duration::from_secs(16) {
                    Decision::Ready(())
                } else {
                    Decision::Blocked
                }
            },
        ));
        assert!(poll!(&mut pending).is_pending());
        tokio::time::advance(Duration::from_secs(16)).await;
        capacity.wake();
        assert_eq!(pending.await, Ok(Some(())));
    }

    #[tokio::test(start_paused = true)]
    async fn release_during_sizing_cannot_be_lost() {
        let capacity = Capacity::new(&RouterConfig::default());
        let room = AtomicBool::default();
        let arrival = Instant::now();
        let result = capacity
            .admit(
                "m",
                arrival,
                || {
                    room.store(true, Ordering::Release);
                    capacity.wake();
                    request_bytes(&serde_json::json!({"prompt": "hello"}))
                },
                |_| async {
                    if room.load(Ordering::Acquire) {
                        Decision::Ready(1)
                    } else {
                        Decision::Blocked
                    }
                },
            )
            .await;
        assert_eq!(result, Ok(Some(1)));
        assert_eq!(Instant::now(), arrival);
        assert_eq!(capacity.0.waiting.lock().bytes, 0);
    }

    #[tokio::test(start_paused = true)]
    async fn expiry_wins_over_a_simultaneous_async_retry() {
        let capacity = Capacity::new(&RouterConfig::default());
        let arrival = Instant::now();
        let deadline = arrival + capacity.0.wait_budget;
        let reserved = AtomicBool::default();
        let first = AtomicBool::new(true);
        let result = capacity
            .admit(
                "m",
                arrival,
                || 2,
                |_| async {
                    if first.swap(false, Ordering::Relaxed) {
                        return Decision::Blocked;
                    }
                    tokio::time::sleep_until(deadline).await;
                    reserved.store(true, Ordering::Relaxed);
                    Decision::Ready(())
                },
            )
            .await;
        assert_eq!(result, Err(CapacityError::Timeout));
        assert!(!reserved.load(Ordering::Relaxed));
        assert!(capacity.0.waiting.lock().pool.is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn count_limit_and_wakeups_preserve_the_original_deadline() {
        let capacity = Capacity::new(&RouterConfig {
            request_timeout_secs: 1,
            ..Default::default()
        });
        let arrival = Instant::now();
        tokio::time::advance(Duration::from_millis(300)).await;
        let mut waiting = Vec::new();
        for _ in 0..MAX_WAITERS {
            let mut request =
                Box::pin(capacity.admit("m", arrival, || 2, |_| async { Decision::<()>::Blocked }));
            assert!(poll!(&mut request).is_pending());
            waiting.push(request);
        }
        assert_eq!(
            capacity
                .admit(
                    "m",
                    arrival,
                    || unreachable!(),
                    |_| async { Decision::Ready(1) }
                )
                .await,
            Err(CapacityError::Full)
        );
        tokio::time::advance(Duration::from_millis(600)).await;
        capacity.wake();
        assert!(poll!(&mut waiting[0]).is_pending());
        tokio::time::advance(Duration::from_millis(100)).await;
        assert_eq!(waiting.remove(0).await, Err(CapacityError::Timeout));
        drop(waiting);
        assert!(capacity.0.waiting.lock().pool.is_empty());
    }
}
