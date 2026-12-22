//! Trust flags and the sensitive-job rule.

use crate::debt::DebtLevel;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrustRecord {
    pub name: String,
    pub ed25519_hex: String,
    /// Manual flag. Required before a direct path is used.
    pub manually_trusted: bool,
    pub quarantined: bool,
    pub verified_blocks: u64,
    pub failed_blocks: u64,
}

impl TrustRecord {
    pub fn established(&self) -> bool {
        !self.quarantined && self.verified_blocks >= 8 && self.failed_blocks == 0
    }

    pub fn audit_rate(&self, established_rate: f64) -> f64 {
        if self.quarantined || !self.established() {
            1.0
        } else {
            established_rate
        }
    }
}

pub fn job_is_sensitive(user_flag: bool, prompt: &str) -> bool {
    if user_flag {
        return true;
    }
    let p = prompt.to_ascii_lowercase();
    p.contains("sensitive")
        || p.contains("pii")
        || p.contains("personally identifiable")
        || p.contains("nsfw")
}

/// Sensitive jobs go only to manually trusted seeds, or stay local.
pub fn seed_allowed_for_job(sensitive: bool, seed_trusted: bool, debt: DebtLevel) -> bool {
    if sensitive && !seed_trusted {
        return false;
    }
    if matches!(debt, DebtLevel::LocalOnly) {
        return false;
    }
    true
}

pub fn direct_path_allowed(manually_trusted: bool) -> bool {
    manually_trusted
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_or_flag_marks_sensitive() {
        assert!(job_is_sensitive(true, "hello"));
        assert!(job_is_sensitive(false, "this job is sensitive"));
        assert!(!job_is_sensitive(false, "embed these prompts"));
    }

    #[test]
    fn sensitive_never_goes_to_untrusted() {
        assert!(!seed_allowed_for_job(true, false, DebtLevel::Current));
        assert!(seed_allowed_for_job(true, true, DebtLevel::Current));
        assert!(!seed_allowed_for_job(false, true, DebtLevel::LocalOnly));
    }
}
