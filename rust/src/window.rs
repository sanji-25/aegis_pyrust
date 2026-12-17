//! In-memory sliding-window velocity and behavioural state per account.
//!
//! Every scored transaction is recorded for its `account_id`. Later calls can
//! ask for the window snapshot instead of sending manual counts. The window
//! keeps transactions from the last 30 days, counts the last 24 hours, and
//! computes a rolling 30-day average amount.

use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

pub const HOUR_MS: u64 = 60 * 60 * 1000;
pub const HOURS_24_MS: u64 = 24 * HOUR_MS;
pub const DAYS_30_MS: u64 = 30 * 24 * HOUR_MS;
const MAX_ENTRIES_PER_ACCOUNT: usize = 1_000;

/// Live behavioural features for an account before the current transaction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowSnapshot {
    pub tx_count_24h: i64,
    pub failed_attempts_24h: i64,
    pub avg_amount_30d: Option<f64>,
}

impl WindowSnapshot {
    pub fn empty() -> Self {
        Self {
            tx_count_24h: 0,
            failed_attempts_24h: 0,
            avg_amount_30d: None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct WindowEntry {
    at_unix_ms: u64,
    amount: f64,
    failed: bool,
}

#[derive(Debug, Default)]
pub struct AccountWindow {
    entries: VecDeque<WindowEntry>,
}

impl AccountWindow {
    /// Compute the window features from entries before `now_unix_ms`.
    pub fn snapshot(&self, now_unix_ms: u64) -> WindowSnapshot {
        let mut tx_count_24h = 0i64;
        let mut failed_attempts_24h = 0i64;
        let mut amount_sum = 0.0f64;
        let mut amount_count = 0u64;

        for entry in &self.entries {
            let age = now_unix_ms.saturating_sub(entry.at_unix_ms);
            if age > DAYS_30_MS {
                continue;
            }
            amount_sum += entry.amount;
            amount_count += 1;
            if age < HOURS_24_MS {
                tx_count_24h += 1;
                if entry.failed {
                    failed_attempts_24h += 1;
                }
            }
        }

        WindowSnapshot {
            tx_count_24h,
            failed_attempts_24h,
            avg_amount_30d: if amount_count > 0 {
                Some(amount_sum / amount_count as f64)
            } else {
                None
            },
        }
    }

    fn prune(&mut self, now_unix_ms: u64) {
        self.entries
            .retain(|entry| now_unix_ms.saturating_sub(entry.at_unix_ms) <= DAYS_30_MS);
        while self.entries.len() > MAX_ENTRIES_PER_ACCOUNT {
            self.entries.pop_front();
        }
    }

    fn record(&mut self, entry: WindowEntry, now_unix_ms: u64) {
        self.entries.push_back(entry);
        self.prune(now_unix_ms);
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.entries.len()
    }
}

/// Thread-safe map of account windows.
#[derive(Debug, Default)]
pub struct VelocityEngine {
    windows: Mutex<HashMap<String, AccountWindow>>,
}

impl VelocityEngine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn snapshot(&self, account_id: &str, now_unix_ms: u64) -> WindowSnapshot {
        let guard = self
            .windows
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard
            .get(account_id)
            .map(|window| window.snapshot(now_unix_ms))
            .unwrap_or_else(WindowSnapshot::empty)
    }

    pub fn record(
        &self,
        account_id: &str,
        amount: f64,
        failed_attempt: bool,
        now_unix_ms: u64,
    ) {
        let mut guard = self
            .windows
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard
            .entry(account_id.to_string())
            .or_default()
            .record(
                WindowEntry {
                    at_unix_ms: now_unix_ms,
                    amount,
                    failed: failed_attempt,
                },
                now_unix_ms,
            );
    }

    #[cfg(test)]
    pub fn entry_count(&self, account_id: &str) -> usize {
        let guard = self
            .windows
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.get(account_id).map(AccountWindow::len).unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u64 = 1_700_000_000_000;

    #[test]
    fn empty_account_has_zero_counts_and_no_average() {
        let engine = VelocityEngine::new();
        assert_eq!(engine.snapshot("acct_none", BASE), WindowSnapshot::empty());
    }

    #[test]
    fn counts_and_averages_follow_the_sliding_windows() {
        let mut window = AccountWindow::default();
        window.record(
            WindowEntry {
                at_unix_ms: BASE,
                amount: 100.0,
                failed: false,
            },
            BASE,
        );
        window.record(
            WindowEntry {
                at_unix_ms: BASE + 2 * HOUR_MS,
                amount: 50.0,
                failed: true,
            },
            BASE + 2 * HOUR_MS,
        );

        let fresh = window.snapshot(BASE + 3 * HOUR_MS);
        assert_eq!(fresh.tx_count_24h, 2);
        assert_eq!(fresh.failed_attempts_24h, 1);
        assert_eq!(fresh.avg_amount_30d, Some(75.0));

        // 25 hours after the first entry: only the second stays in the 24h window.
        let next_day = window.snapshot(BASE + 25 * HOUR_MS);
        assert_eq!(next_day.tx_count_24h, 1);
        assert_eq!(next_day.failed_attempts_24h, 1);
        assert_eq!(next_day.avg_amount_30d, Some(75.0));

        // 31 days later: nothing is left in the 30-day average.
        let old = window.snapshot(BASE + 31 * 24 * HOUR_MS);
        assert_eq!(old.tx_count_24h, 0);
        assert_eq!(old.failed_attempts_24h, 0);
        assert_eq!(old.avg_amount_30d, None);
    }

    #[test]
    fn recording_prunes_entries_older_than_30_days() {
        let mut window = AccountWindow::default();
        window.record(
            WindowEntry {
                at_unix_ms: BASE,
                amount: 10.0,
                failed: false,
            },
            BASE,
        );
        let later = BASE + 31 * 24 * HOUR_MS;
        window.record(
            WindowEntry {
                at_unix_ms: later,
                amount: 30.0,
                failed: false,
            },
            later,
        );
        assert_eq!(window.len(), 1);
        assert_eq!(window.snapshot(later).avg_amount_30d, Some(30.0));
    }

    #[test]
    fn accounts_are_isolated() {
        let engine = VelocityEngine::new();
        engine.record("acct_a", 20.0, false, BASE);
        engine.record("acct_a", 40.0, true, BASE + 1);
        engine.record("acct_b", 10.0, false, BASE);

        let a = engine.snapshot("acct_a", BASE + 2);
        assert_eq!(a.tx_count_24h, 2);
        assert_eq!(a.failed_attempts_24h, 1);
        assert_eq!(a.avg_amount_30d, Some(30.0));

        let b = engine.snapshot("acct_b", BASE + 2);
        assert_eq!(b.tx_count_24h, 1);
        assert_eq!(b.failed_attempts_24h, 0);
        assert_eq!(b.avg_amount_30d, Some(10.0));

        assert_eq!(engine.entry_count("acct_a"), 2);
        assert_eq!(engine.entry_count("acct_b"), 1);
    }
}
