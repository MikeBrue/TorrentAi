//! Append-only requester journal keyed by (job_id, chunk_id), with a checksum.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JournalEntry {
    pub job_id_hex: String,
    pub chunk_id: u64,
    pub output_hex: String,
    pub checksum: String,
}

pub struct Journal {
    path: PathBuf,
}

impl Journal {
    pub fn open(dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(dir)?;
        Ok(Self {
            path: dir.join("journal.jsonl"),
        })
    }

    pub fn append(&self, job_id: &[u8; 16], chunk_id: u64, output: &[u8]) -> Result<()> {
        let checksum = blake3::hash(output).to_hex().to_string();
        let entry = JournalEntry {
            job_id_hex: hex::encode(job_id),
            chunk_id,
            output_hex: hex::encode(output),
            checksum,
        };
        let mut f = OpenOptions::new().create(true).append(true).open(&self.path)?;
        writeln!(f, "{}", serde_json::to_string(&entry)?)?;
        f.flush()?;
        Ok(())
    }

    pub fn replay(&self) -> Result<Vec<( [u8; 16], u64, Vec<u8>)>> {
        if !self.path.exists() {
            return Ok(vec![]);
        }
        let f = File::open(&self.path)?;
        let mut out = Vec::new();
        for line in BufReader::new(f).lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let entry: JournalEntry = serde_json::from_str(&line)?;
            let bytes = hex::decode(&entry.output_hex)?;
            let checksum = blake3::hash(&bytes).to_hex().to_string();
            if checksum != entry.checksum {
                bail!("journal checksum mismatch for chunk {}", entry.chunk_id);
            }
            let raw = hex::decode(&entry.job_id_hex)?;
            if raw.len() != 16 {
                bail!("bad job id in journal");
            }
            let mut job = [0u8; 16];
            job.copy_from_slice(&raw);
            out.push((job, entry.chunk_id, bytes));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;

    #[test]
    fn journal_roundtrip() {
        let dir = env::temp_dir().join(format!("tai-j-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let j = Journal::open(&dir).unwrap();
        j.append(&[1u8; 16], 7, b"abc").unwrap();
        let rows = j.replay().unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].2, b"abc");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
