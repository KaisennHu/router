//! Keyed, cancellation-safe FIFO storage shared by native and Program admission.
//! Callers own the locks, eligibility checks, deadlines and resource budgets.

use super::{ContextTokens, ProgramRef, ProgramRequestHints};
use std::collections::{HashMap, VecDeque};
use std::hash::Hash;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::Notify;

/// The notifier is also a unique identity, including after dequeue and re-enqueue.
#[derive(Debug, Clone)]
pub struct RequestHandle<K> {
    pub(super) key: K,
    notifier: Arc<Notify>,
}

impl<K> RequestHandle<K> {
    /// Wait until the scheduler changes the front request's eligibility.
    pub async fn notified(&self) {
        self.notifier.notified().await;
    }
}

pub type ProgramRequestHandle = RequestHandle<ProgramRef>;

impl ProgramRequestHandle {
    /// Exact Program generation that owns this request.
    pub fn program(&self) -> &ProgramRef {
        &self.key
    }
}

#[derive(Debug, Clone)]
pub(crate) struct PendingProgramRequest {
    pub(crate) arrived_at: Instant,
    pub(crate) context: ContextTokens,
    pub(crate) routing_text: Option<String>,
    pub(crate) hints: ProgramRequestHints,
}

#[derive(Debug)]
struct Entry<T> {
    value: T,
    notifier: Arc<Notify>,
}

/// Callers keep one queue per Program generation or native placement key.
#[derive(Debug)]
pub(crate) struct RequestPool<K = ProgramRef, T = PendingProgramRequest> {
    requests: HashMap<K, VecDeque<Entry<T>>>,
    retained_request_count: usize,
}

impl<K, T> Default for RequestPool<K, T> {
    fn default() -> Self {
        Self {
            requests: HashMap::new(),
            retained_request_count: 0,
        }
    }
}

impl<K: Clone + Eq + Hash, T> RequestPool<K, T> {
    pub(super) fn push(&mut self, key: K, value: T) -> RequestHandle<K> {
        let notifier = Arc::new(Notify::new());
        self.requests
            .entry(key.clone())
            .or_default()
            .push_back(Entry {
                value,
                notifier: notifier.clone(),
            });
        self.retained_request_count += 1;
        RequestHandle { key, notifier }
    }

    pub(crate) fn front(&self, handle: &RequestHandle<K>) -> Option<&T> {
        self.requests
            .get(&handle.key)?
            .front()
            .filter(|entry| Arc::ptr_eq(&entry.notifier, &handle.notifier))
            .map(|entry| &entry.value)
    }

    pub(crate) fn take_front(&mut self, handle: &RequestHandle<K>) -> Option<T> {
        let queue = self.requests.get_mut(&handle.key)?;
        if !Arc::ptr_eq(&queue.front()?.notifier, &handle.notifier) {
            return None;
        }
        let entry = queue.pop_front()?;
        self.retained_request_count -= 1;
        if queue.is_empty() {
            self.requests.remove(&handle.key);
        }
        Some(entry.value)
    }

    /// Returns whether cancellation removed the head of the queue.
    pub(crate) fn cancel(&mut self, handle: &RequestHandle<K>) -> Option<bool> {
        let queue = self.requests.get_mut(&handle.key)?;
        let position = queue
            .iter()
            .position(|entry| Arc::ptr_eq(&entry.notifier, &handle.notifier))?;
        queue.remove(position);
        self.retained_request_count -= 1;
        if queue.is_empty() {
            self.requests.remove(&handle.key);
        }
        Some(position == 0)
    }

    pub(crate) fn notify_front(&self, key: &K) {
        if let Some(entry) = self.requests.get(key).and_then(VecDeque::front) {
            entry.notifier.notify_one();
        }
    }

    pub(super) fn notify_heads(&self) {
        for queue in self.requests.values() {
            if let Some(entry) = queue.front() {
                entry.notifier.notify_one();
            }
        }
    }

    pub(super) fn contains<Q: ?Sized + Eq + Hash>(&self, key: &Q) -> bool
    where
        K: std::borrow::Borrow<Q>,
    {
        self.requests.contains_key(key)
    }

    pub(crate) fn len(&self) -> usize {
        self.retained_request_count
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.retained_request_count == 0
    }
}

impl RequestPool {
    pub(crate) fn retain(
        &mut self,
        program: ProgramRef,
        arrived_at: Instant,
        context: ContextTokens,
        routing_text: Option<&str>,
        hints: ProgramRequestHints,
    ) -> ProgramRequestHandle {
        self.push(
            program,
            PendingProgramRequest {
                arrived_at,
                context,
                routing_text: routing_text.map(str::to_string),
                hints,
            },
        )
    }

    /// Number of retained requests for an exact Program generation.
    pub(crate) fn program_len(&self, program: &ProgramRef) -> usize {
        self.requests.get(program).map_or(0, VecDeque::len)
    }

    pub(crate) fn front_arrived_at(&self, program: &ProgramRef) -> Option<Instant> {
        self.requests
            .get(program)?
            .front()
            .map(|entry| entry.value.arrived_at)
    }

    /// Request-scoped scheduling hints for the Program's front request.
    pub(crate) fn front_hints(&self, program: &ProgramRef) -> Option<&ProgramRequestHints> {
        self.requests
            .get(program)
            .and_then(VecDeque::front)
            .map(|entry| &entry.value.hints)
    }

    /// Prompt estimate belonging to the Program's front (oldest) retained turn.
    pub(crate) fn front_context_tokens(&self, program: &ProgramRef) -> Option<usize> {
        self.requests
            .get(program)
            .and_then(VecDeque::front)
            .map(|entry| entry.value.context.tokens())
    }

    /// Replace retained facts atomically; report the largest changed demand per Program.
    pub(crate) fn update_contexts(
        &mut self,
        mut update: impl FnMut(&ProgramRef, ContextTokens) -> ContextTokens,
    ) -> Vec<(ProgramRef, ContextTokens)> {
        let mut changes = Vec::new();
        for (program, requests) in &mut self.requests {
            let mut changed_context: Option<ContextTokens> = None;
            for Entry { value: request, .. } in requests {
                let context = update(program, request.context);
                if context != request.context {
                    request.context = context;
                    changed_context = Some(
                        changed_context.map_or(context, |previous| previous.max_with(context)),
                    );
                }
            }
            if let Some(context) = changed_context {
                changes.push((program.clone(), context));
            }
        }
        changes
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::program_core::ContextTokens as CT;

    fn program(generation: u64) -> ProgramRef {
        ProgramRef::new("model".into(), "program".into(), generation)
    }

    #[test]
    fn retains_fifo_order_per_exact_generation() {
        let mut pool = RequestPool::default();
        let program = program(1);
        let first = pool.retain(
            program.clone(),
            Instant::now(),
            CT::estimated(100),
            None,
            ProgramRequestHints::default(),
        );
        let second = pool.retain(
            program.clone(),
            Instant::now(),
            CT::estimated(200),
            Some("text"),
            ProgramRequestHints::default(),
        );
        assert_eq!(pool.len(), 2);
        assert_eq!(pool.program_len(&program), 2);
        assert!(pool.front(&second).is_none());
        assert_eq!(pool.front(&first).unwrap().context.tokens(), 100);
        assert_eq!(pool.take_front(&first).unwrap().context.tokens(), 100);
        assert_eq!(
            pool.front(&second).unwrap().routing_text.as_deref(),
            Some("text")
        );
        assert_eq!(pool.take_front(&second).unwrap().context.tokens(), 200);
        assert!(pool.is_empty());
    }

    #[test]
    fn cancellation_reports_front_without_touching_new_generation() {
        let mut pool = RequestPool::default();
        let old = program(1);
        let replacement = program(2);
        let old_front = pool.retain(
            old.clone(),
            Instant::now(),
            CT::estimated(100),
            None,
            ProgramRequestHints::default(),
        );
        let old_tail = pool.retain(
            old.clone(),
            Instant::now(),
            CT::estimated(110),
            None,
            ProgramRequestHints::default(),
        );
        let new_front = pool.retain(
            replacement.clone(),
            Instant::now(),
            CT::estimated(120),
            None,
            ProgramRequestHints::default(),
        );
        assert_eq!(pool.cancel(&old_tail), Some(false));
        assert_eq!(pool.cancel(&old_front), Some(true));
        assert_eq!(pool.program_len(&old), 0);
        assert_eq!(pool.program_len(&replacement), 1);
        assert_eq!(pool.front(&new_front).unwrap().context.tokens(), 120);
    }

    #[tokio::test]
    async fn notification_wakes_only_the_program_front() {
        let mut pool = RequestPool::default();
        let program = program(1);
        let front = pool.retain(
            program.clone(),
            Instant::now(),
            CT::estimated(100),
            None,
            ProgramRequestHints::default(),
        );
        let tail = pool.retain(
            program.clone(),
            Instant::now(),
            CT::estimated(110),
            None,
            ProgramRequestHints::default(),
        );
        pool.notify_front(&program);
        tokio::time::timeout(std::time::Duration::from_millis(10), front.notified())
            .await
            .expect("front request should be notified");
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(1), tail.notified())
                .await
                .is_err()
        );
    }
}
