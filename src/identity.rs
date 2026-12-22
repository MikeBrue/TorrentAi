//! Ed25519 node identity. The same key identifies the node in debt and trust records.

use anyhow::{Context, Result};
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use rand::rngs::OsRng;
use std::fs;
use std::path::Path;

#[derive(Clone)]
pub struct Identity {
    signing: SigningKey,
}

impl Identity {
    pub fn generate() -> Self {
        Self {
            signing: SigningKey::generate(&mut OsRng),
        }
    }

    pub fn load_or_create(path: &Path) -> Result<Self> {
        if path.exists() {
            let bytes = fs::read(path).with_context(|| format!("read identity {}", path.display()))?;
            anyhow::ensure!(bytes.len() == 32, "identity file must be 32 bytes");
            let mut key = [0u8; 32];
            key.copy_from_slice(&bytes);
            Ok(Self {
                signing: SigningKey::from_bytes(&key),
            })
        } else {
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)?;
            }
            let id = Self::generate();
            fs::write(path, id.signing.to_bytes())?;
            Ok(id)
        }
    }

    pub fn public_bytes(&self) -> [u8; 32] {
        self.signing.verifying_key().to_bytes()
    }

    pub fn public_hex(&self) -> String {
        hex::encode(self.public_bytes())
    }

    pub fn node_id(&self) -> String {
        hex::encode(&self.public_bytes()[..8])
    }

    pub fn sign(&self, msg: &[u8]) -> [u8; 64] {
        self.signing.sign(msg).to_bytes()
    }

    pub fn verifying_key(&self) -> VerifyingKey {
        self.signing.verifying_key()
    }
}

pub fn verify_sig(public: &[u8; 32], msg: &[u8], sig: &[u8; 64]) -> bool {
    let Ok(vk) = VerifyingKey::from_bytes(public) else {
        return false;
    };
    let signature = Signature::from_bytes(sig);
    vk.verify(msg, &signature).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sign_and_verify() {
        let id = Identity::generate();
        let sig = id.sign(b"torrentai");
        assert!(verify_sig(&id.public_bytes(), b"torrentai", &sig));
        assert!(!verify_sig(&id.public_bytes(), b"other", &sig));
    }
}
