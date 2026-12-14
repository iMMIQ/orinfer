//! First-class hybrid request-private state contracts shared across model families.
use crate::{artifact::Result, model::Manifest};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Fundamental storage and lifecycle semantics for request-private model state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StateKind {
    /// Append-only token-indexed state (e.g., INT8 KV cache + scales) backed by
    /// VMM fixed virtual addresses with demand-mapped pages and page-level COW.
    GrowableShared,
    /// Fixed-extent per-request recurrent/rolling state (e.g., FP32 GDN state,
    /// Conv1D history, QSA index, MTP hidden ring) snapshotted whole at radix
    /// endpoints and restored atomically on speculative rollback.
    FixedSnapshot,
    /// Host-resident or host-indexed tables and histories (e.g., Engram / PLE /
    /// token lookup tables) prefetched asynchronously into device staging.
    HostIndexed,
}

/// Declarative descriptor of one request-private state buffer.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StateDescriptor {
    pub buffer: String,
    pub kind: StateKind,
    pub bytes: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub row_bytes: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens_per_row: Option<usize>,
    #[serde(default)]
    pub circular: bool,
    #[serde(default)]
    pub rollback_supported: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub address_table_column: Option<usize>,
}

impl StateDescriptor {
    pub fn validate(&self) -> Result<()> {
        if self.buffer.is_empty() {
            return Err("State descriptor requires a non-empty buffer name".into());
        }
        match self.kind {
            StateKind::GrowableShared => {
                if self.bytes == 0
                    || self.row_bytes.is_none_or(|n| n == 0)
                    || self.tokens_per_row.is_none_or(|n| n == 0)
                    || self.circular
                {
                    return Err(format!(
                        "{}: growable shared state requires non-zero non-circular token layout",
                        self.buffer
                    ));
                }
            }
            StateKind::FixedSnapshot => {
                if self.bytes == 0 {
                    return Err(format!(
                        "{}: fixed snapshot state requires non-zero byte extent",
                        self.buffer
                    ));
                }
            }
            StateKind::HostIndexed => {}
        }
        Ok(())
    }
}

/// Derive hybrid state descriptors from a CUDA Schema 2 manifest.
pub fn classify_cuda_manifest(manifest: &Manifest) -> Result<Vec<StateDescriptor>> {
    let mut descriptors = Vec::new();
    let mut seen = BTreeSet::new();
    let table_columns: std::collections::BTreeMap<&str, usize> = manifest
        .packet_table
        .as_ref()
        .map(|table| {
            table
                .columns
                .iter()
                .enumerate()
                .map(|(idx, name)| (name.as_str(), idx))
                .collect()
        })
        .unwrap_or_default();

    let kv_buffers: std::collections::BTreeMap<&str, (usize, usize)> = manifest
        .kv_cache
        .as_ref()
        .map(|kv| {
            kv.buffers
                .iter()
                .map(|(name, &row_bytes)| {
                    let tokens_per_row = kv.prefix_divisors.get(name).copied().unwrap_or(1).max(1);
                    (name.as_str(), (row_bytes, tokens_per_row))
                })
                .collect()
        })
        .unwrap_or_default();

    let reset_set: BTreeSet<&str> = manifest.reset_buffers.iter().map(String::as_str).collect();
    let has_mtp = manifest.mtp.is_some();

    for buffer in &manifest.buffers {
        if buffer.data.is_some() {
            continue;
        }
        let bytes = buffer.bytes()?;
        if let Some(&(row_bytes, tokens_per_row)) = kv_buffers.get(buffer.name.as_str()) {
            let desc = StateDescriptor {
                buffer: buffer.name.clone(),
                kind: StateKind::GrowableShared,
                bytes,
                row_bytes: Some(row_bytes),
                tokens_per_row: Some(tokens_per_row),
                circular: false,
                rollback_supported: has_mtp,
                address_table_column: table_columns.get(buffer.name.as_str()).copied(),
            };
            desc.validate()?;
            seen.insert(buffer.name.clone());
            descriptors.push(desc);
        } else if reset_set.contains(buffer.name.as_str())
            || table_columns.contains_key(buffer.name.as_str())
        {
            if !seen.insert(buffer.name.clone()) {
                continue;
            }
            let desc = StateDescriptor {
                buffer: buffer.name.clone(),
                kind: StateKind::FixedSnapshot,
                bytes,
                row_bytes: None,
                tokens_per_row: None,
                circular: false,
                rollback_supported: has_mtp,
                address_table_column: table_columns.get(buffer.name.as_str()).copied(),
            };
            desc.validate()?;
            descriptors.push(desc);
        }
    }

    if let Some(assets) = &manifest.input_assets {
        let desc = StateDescriptor {
            buffer: assets.file.clone(),
            kind: StateKind::HostIndexed,
            bytes: 0,
            row_bytes: None,
            tokens_per_row: None,
            circular: false,
            rollback_supported: false,
            address_table_column: None,
        };
        desc.validate()?;
        descriptors.push(desc);
    }

    Ok(descriptors)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_descriptor_validates_hybrid_invariants() {
        let kv = StateDescriptor {
            buffer: "k_cache_0".into(),
            kind: StateKind::GrowableShared,
            bytes: 1 << 20,
            row_bytes: Some(512),
            tokens_per_row: Some(1),
            circular: false,
            rollback_supported: true,
            address_table_column: Some(0),
        };
        assert!(kv.validate().is_ok());

        let bad_circular_kv = StateDescriptor {
            circular: true,
            ..kv.clone()
        };
        assert!(bad_circular_kv.validate().is_err());

        let gdn = StateDescriptor {
            buffer: "gdn_state_0".into(),
            kind: StateKind::FixedSnapshot,
            bytes: 65536,
            row_bytes: None,
            tokens_per_row: None,
            circular: false,
            rollback_supported: true,
            address_table_column: Some(1),
        };
        assert!(gdn.validate().is_ok());

        let host = StateDescriptor {
            buffer: "cache/cpu/ple.json".into(),
            kind: StateKind::HostIndexed,
            bytes: 0,
            row_bytes: None,
            tokens_per_row: None,
            circular: false,
            rollback_supported: false,
            address_table_column: None,
        };
        assert!(host.validate().is_ok());
    }
}
