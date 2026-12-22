//! Local debt counter. Credits are gone. Matching compute is verified FLOPs plus 1/10 availability.
//! The counter decays toward current at 1/10 of maximum availability.

use crate::config::PlaceholderConfig;
use serde::{Deserialize, Serialize};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DebtLevel {
    Ahead,
    Current,
    Behind,
    Restricted,
    LocalOnly,
}

impl DebtLevel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ahead => "ahead",
            Self::Current => "current",
            Self::Behind => "behind",
            Self::Restricted => "restricted",
            Self::LocalOnly => "local_only",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DebtCounter {
    /// Compute put up for other participants, in FLOP-equivalents.
    pub put_up: f64,
    /// Compute received from other participants.
    pub received: f64,
    pub availability_seconds: f64,
    pub last_decay_unix_ms: u64,
    pub newcomer: bool,
    /// Max availability contribution rate, FLOP-equivalents per second.
    pub max_availability_rate: f64,
}

impl DebtCounter {
    pub fn new(max_availability_rate: f64) -> Self {
        Self {
            put_up: 0.0,
            received: 0.0,
            availability_seconds: 0.0,
            last_decay_unix_ms: now_ms(),
            newcomer: true,
            max_availability_rate,
        }
    }

    pub fn record_verified_work_for_other(&mut self, flops: f64) {
        self.decay_to_now();
        self.put_up += flops;
        self.newcomer = false;
    }

    pub fn record_received(&mut self, flops: f64) {
        self.decay_to_now();
        self.received += flops;
        self.newcomer = false;
    }

    /// Availability counts at 1/10 of computing time, and only toward other participants.
    pub fn record_availability_for_others(&mut self, seconds: f64) {
        self.decay_to_now();
        self.availability_seconds += seconds;
        self.put_up += 0.1 * seconds * self.max_availability_rate;
    }

    /// Self-work never counts.
    pub fn record_self_work(&mut self, _flops: f64) {}

    pub fn decay_to_now(&mut self) {
        let now = now_ms();
        let dt = (now.saturating_sub(self.last_decay_unix_ms)) as f64 / 1000.0;
        self.last_decay_unix_ms = now;
        if dt <= 0.0 {
            return;
        }
        // Decay rate equals availability weight: 1/10 of maximum availability.
        let decay = 0.1 * self.max_availability_rate * dt;
        let surplus = self.put_up - self.received;
        if surplus.abs() <= decay {
            let mid = (self.put_up + self.received) / 2.0;
            self.put_up = mid;
            self.received = mid;
        } else if surplus > 0.0 {
            self.put_up -= decay;
        } else {
            self.received -= decay;
        }
        if self.put_up < 0.0 {
            self.put_up = 0.0;
        }
        if self.received < 0.0 {
            self.received = 0.0;
        }
    }

    pub fn ratio(&self) -> f64 {
        if self.received <= 1.0 {
            if self.put_up > 1.0 {
                2.0
            } else {
                1.0
            }
        } else {
            self.put_up / self.received
        }
    }

    pub fn level(&self, p: &PlaceholderConfig) -> DebtLevel {
        if self.newcomer {
            return DebtLevel::Current;
        }
        let r = self.ratio();
        if r >= p.debt_ahead_ratio {
            DebtLevel::Ahead
        } else if r >= p.debt_behind_ratio {
            DebtLevel::Current
        } else if r >= p.debt_restricted_ratio {
            DebtLevel::Behind
        } else if r >= p.debt_local_only_ratio || self.received < p.debt_grace_flops {
            DebtLevel::Restricted
        } else {
            DebtLevel::LocalOnly
        }
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn newcomer_starts_current() {
        let d = DebtCounter::new(1000.0);
        assert_eq!(d.level(&PlaceholderConfig::default()), DebtLevel::Current);
    }

    #[test]
    fn self_work_does_not_count() {
        let mut d = DebtCounter::new(1000.0);
        d.record_self_work(1_000_000.0);
        assert_eq!(d.put_up, 0.0);
    }

    #[test]
    fn received_without_match_drops_level() {
        let mut d = DebtCounter::new(1.0);
        d.record_received(100.0);
        let mut p = PlaceholderConfig::default();
        p.debt_grace_flops = 0.0;
        assert_eq!(d.level(&p), DebtLevel::LocalOnly);
        p.debt_grace_flops = 1.0e12;
        assert_eq!(d.level(&p), DebtLevel::Restricted);
    }

    #[test]
    fn availability_counts_at_one_tenth() {
        let mut d = DebtCounter::new(100.0);
        d.record_availability_for_others(10.0);
        // 0.1 * 10s * 100 = 100
        assert!((d.put_up - 100.0).abs() < 1.0);
    }
}
