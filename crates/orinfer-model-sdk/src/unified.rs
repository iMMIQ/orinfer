//! Unified Schema-3 execution plan IR normalizing CUDA Schema-2 and Ascend Schema-1 plans.
use crate::{
    artifact::{FileIdentity, Result},
    device::{Backend, Target},
    model::{Manifest, Operation},
    operators::rows::RowExecution,
    packet::PacketTable,
    state::{StateDescriptor, StateKind, classify_cuda_manifest},
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const UNIFIED_PLAN_SCHEMA_VERSION: u32 = 3;

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Topology {
    pub ranks: usize,
    pub rank_ids: Vec<u32>,
}

impl Topology {
    pub fn single_device() -> Self {
        Self {
            ranks: 1,
            rank_ids: vec![0],
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.ranks == 0 || self.rank_ids.len() != self.ranks {
            return Err("Unified plan topology requires matching non-empty ranks".into());
        }
        let unique: BTreeSet<u32> = self.rank_ids.iter().copied().collect();
        if unique.len() != self.ranks {
            return Err("Unified plan topology contains duplicate rank IDs".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct HostTableBinding {
    pub name: String,
    pub asset: FileIdentity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CollectiveKind {
    AllReduce,
    AllGather,
    ReduceScatter,
    AllToAllV,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BranchKind {
    Fork,
    Switch,
    Join,
}

/// Backend-neutral execution operation unifying CUDA `Operation` and Ascend `Instruction`.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum UnifiedOp {
    Kernel {
        name: String,
    },
    Copy {
        source: String,
        destination: String,
        bytes: usize,
    },
    Zero {
        destination: String,
        bytes: usize,
    },
    Collective {
        collective: CollectiveKind,
        input: String,
        output: String,
        count: usize,
        dtype: String,
    },
    VendorOp {
        op: String,
        inputs: Vec<String>,
        outputs: Vec<String>,
    },
    Branch {
        action: BranchKind,
    },
}

impl From<&Operation> for UnifiedOp {
    fn from(op: &Operation) -> Self {
        match op {
            Operation::Kernel { name } => Self::Kernel { name: name.clone() },
            Operation::Copy {
                source,
                destination,
                bytes,
            } => Self::Copy {
                source: source.clone(),
                destination: destination.clone(),
                bytes: *bytes,
            },
            Operation::Zero { destination, bytes } => Self::Zero {
                destination: destination.clone(),
                bytes: *bytes,
            },
        }
    }
}

/// Summary descriptor used to normalize legacy Ascend Schema-1 plans into `UnifiedPlan`.
#[derive(Clone, Debug)]
pub struct AscendPlanSummary {
    pub target: Target,
    pub architecture: String,
    pub compute_policy: String,
    pub rank_ids: Vec<u32>,
    pub max_context: usize,
    pub vocab: usize,
    pub states: Vec<StateDescriptor>,
    pub host_tables: Vec<HostTableBinding>,
    pub programs: BTreeMap<String, Vec<UnifiedOp>>,
}

/// Unified Schema-3 execution plan shared across single-device CUDA and multi-rank Ascend.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct UnifiedPlan {
    pub schema_version: u32,
    pub target: Target,
    pub architecture: String,
    pub compute_policy: String,
    pub topology: Topology,
    pub max_context: usize,
    pub vocab: usize,
    #[serde(default)]
    pub states: Vec<StateDescriptor>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub host_tables: Vec<HostTableBinding>,
    pub programs: BTreeMap<String, Vec<UnifiedOp>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub packet_table: Option<PacketTable>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub row_execution: Option<RowExecution>,
}

impl UnifiedPlan {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != UNIFIED_PLAN_SCHEMA_VERSION {
            return Err(format!(
                "Unsupported unified plan schema_version {}; expected {}",
                self.schema_version, UNIFIED_PLAN_SCHEMA_VERSION
            ));
        }
        self.target.validate()?;
        self.topology.validate()?;
        if self.architecture.is_empty()
            || self.compute_policy.is_empty()
            || self.max_context == 0
            || self.vocab == 0
            || self.programs.is_empty()
        {
            return Err(
                "Unified plan requires non-empty architecture, policy, dimensions, and programs"
                    .into(),
            );
        }
        let mut state_names = BTreeSet::new();
        for state in &self.states {
            state.validate()?;
            if !state_names.insert(&state.buffer) {
                return Err(format!("Duplicate unified state buffer {:?}", state.buffer));
            }
        }
        for table in &self.host_tables {
            if table.name.is_empty() || table.asset.file.is_empty() {
                return Err("Invalid host table binding in unified plan".into());
            }
        }
        for (name, ops) in &self.programs {
            if ops.is_empty() {
                return Err(format!("Unified plan program {name:?} is empty"));
            }
            validate_program_ops(name, ops, self.topology.ranks)?;
        }
        Ok(())
    }

    /// Normalize an existing CUDA Schema-2 `Manifest` into `UnifiedPlan` Schema 3.
    pub fn from_cuda_manifest(
        manifest: &Manifest,
        architecture: impl Into<String>,
        compute_policy: impl Into<String>,
    ) -> Result<Self> {
        let target = Target::from_package(&manifest.target)?;
        if target.backend != Backend::Cuda {
            return Err("CUDA manifest normalizer requires a CUDA package target".into());
        }
        let states = classify_cuda_manifest(manifest)?;
        let mut host_tables = Vec::new();
        if let Some(asset) = &manifest.input_assets {
            host_tables.push(HostTableBinding {
                name: "input_assets".into(),
                asset: asset.clone(),
            });
        }
        let programs = manifest
            .programs
            .iter()
            .map(|(name, ops)| (name.clone(), ops.iter().map(UnifiedOp::from).collect()))
            .collect();
        let plan = Self {
            schema_version: UNIFIED_PLAN_SCHEMA_VERSION,
            target,
            architecture: architecture.into(),
            compute_policy: compute_policy.into(),
            topology: Topology::single_device(),
            max_context: manifest.max_context,
            vocab: manifest.vocab,
            states,
            host_tables,
            programs,
            packet_table: manifest.packet_table.as_deref().cloned(),
            row_execution: manifest.row_execution.clone(),
        };
        plan.validate()?;
        Ok(plan)
    }

    /// Normalize a legacy Ascend Schema-1 plan summary into `UnifiedPlan` Schema 3.
    pub fn from_ascend_summary(summary: AscendPlanSummary) -> Result<Self> {
        if summary.target.backend != Backend::Ascend {
            return Err("Ascend plan normalizer requires an Ascend package target".into());
        }
        let topology = Topology {
            ranks: summary.rank_ids.len(),
            rank_ids: summary.rank_ids,
        };
        let plan = Self {
            schema_version: UNIFIED_PLAN_SCHEMA_VERSION,
            target: summary.target,
            architecture: summary.architecture,
            compute_policy: summary.compute_policy,
            topology,
            max_context: summary.max_context,
            vocab: summary.vocab,
            states: summary.states,
            host_tables: summary.host_tables,
            programs: summary.programs,
            packet_table: None,
            row_execution: None,
        };
        plan.validate()?;
        Ok(plan)
    }

    pub fn states_of_kind(&self, kind: StateKind) -> impl Iterator<Item = &StateDescriptor> {
        self.states.iter().filter(move |s| s.kind == kind)
    }
}

fn validate_program_ops(program: &str, ops: &[UnifiedOp], ranks: usize) -> Result<()> {
    let mut branch_stack: Vec<bool> = Vec::new();
    for op in ops {
        match op {
            UnifiedOp::Kernel { name } => {
                if name.is_empty() {
                    return Err(format!("{program}: empty kernel operation name"));
                }
            }
            UnifiedOp::Copy {
                source,
                destination,
                bytes,
            } => {
                if source.is_empty() || destination.is_empty() || *bytes == 0 {
                    return Err(format!("{program}: invalid copy operation"));
                }
            }
            UnifiedOp::Zero { destination, bytes } => {
                if destination.is_empty() || *bytes == 0 {
                    return Err(format!("{program}: invalid zero operation"));
                }
            }
            UnifiedOp::Collective {
                input,
                output,
                count,
                dtype,
                ..
            } => {
                if ranks < 2 {
                    return Err(format!(
                        "{program}: collective operation requires topology ranks >= 2"
                    ));
                }
                if branch_stack.contains(&false) {
                    return Err(format!(
                        "{program}: collective operations must stay on the main branch"
                    ));
                }
                if input.is_empty() || output.is_empty() || *count == 0 || dtype.is_empty() {
                    return Err(format!("{program}: invalid collective operation"));
                }
            }
            UnifiedOp::VendorOp {
                op,
                inputs,
                outputs,
            } => {
                if op.is_empty() || inputs.is_empty() || outputs.is_empty() {
                    return Err(format!("{program}: invalid vendor operation"));
                }
            }
            UnifiedOp::Branch {
                action: BranchKind::Fork,
            } => {
                if branch_stack.len() == 8 {
                    return Err(format!("{program}: branch nesting exceeds eight streams"));
                }
                branch_stack.push(false);
            }
            UnifiedOp::Branch {
                action: BranchKind::Switch,
            } => match branch_stack.last_mut() {
                Some(switched @ false) => *switched = true,
                _ => return Err(format!("{program}: branch switch requires an open fork")),
            },
            UnifiedOp::Branch {
                action: BranchKind::Join,
            } => {
                if branch_stack.pop() != Some(true) {
                    return Err(format!("{program}: branch join requires a switched branch"));
                }
            }
        }
    }
    if !branch_stack.is_empty() {
        return Err(format!("{program}: unjoined branch in unified plan"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::artifact::{Access, Buffer, Dtype};
    use crate::model::{KvCache, Manifest, Operation};

    fn cuda_manifest_fixture() -> Manifest {
        Manifest {
            input_assets: None,
            schema_version: 2,
            target: "sm_87".into(),
            model: "qwen3.8-27b".into(),
            chunk_tokens: 512,
            prefill_plans: vec![],
            max_context: 262_144,
            kv_cache: Some(KvCache {
                prefix_divisors: BTreeMap::new(),
                direct_prefill: true,
                demand_mapping: true,
                buffers: BTreeMap::from([("k_cache_0".into(), 512)]),
                prefill_workspace: BTreeMap::new(),
                growth: BTreeMap::new(),
            }),
            vocab: 151_936,
            toolchain: BTreeMap::new(),
            buffers: vec![
                Buffer {
                    name: "k_cache_0".into(),
                    dtype: Dtype::I8,
                    shape: vec![262_144, 512],
                    layout: "row_major".into(),
                    alignment: 256,
                    access: Access::ReadWrite,
                    data: None,
                },
                Buffer {
                    name: "gdn_state_0".into(),
                    dtype: Dtype::F32,
                    shape: vec![16, 128, 128],
                    layout: "row_major".into(),
                    alignment: 256,
                    access: Access::ReadWrite,
                    data: None,
                },
            ],
            kernels: vec![],
            programs: BTreeMap::from([(
                "decode".into(),
                vec![Operation::Kernel {
                    name: "layer0/attn".into(),
                }],
            )]),
            row_execution: None,
            graph_branches: BTreeMap::new(),
            reset_buffers: vec!["gdn_state_0".into()],
            input: "Input".into(),
            token: "Token".into(),
            status: "Status".into(),
            logits: "Logits".into(),
            position: "Position".into(),
            weight_bytes: 0,
            weight_parameters: 0,
            weight_scope: "test".into(),
            vision: None,
            audio: None,
            embedding: None,
            reranking: None,
            decision: None,
            mtp: None,
            packet_table: None,
            batch_profiles: vec![],
            dynamic_batch_kernels: BTreeMap::new(),
            prefill_batch_profiles: vec![],
            greedy_sampling: false,
            gdn_execution: None,
            sampling: None,
            batch_gdn: false,
            state_pointer_table: None,
            segment_controls: None,
            batch_layout: None,
        }
    }

    #[test]
    fn cuda_manifest_normalizes_to_valid_unified_schema_3() {
        let manifest = cuda_manifest_fixture();
        let unified =
            UnifiedPlan::from_cuda_manifest(&manifest, "qwen3_5", "int8_quality").unwrap();
        assert_eq!(unified.schema_version, UNIFIED_PLAN_SCHEMA_VERSION);
        assert_eq!(unified.topology.ranks, 1);
        assert_eq!(unified.states_of_kind(StateKind::GrowableShared).count(), 1);
        assert_eq!(unified.states_of_kind(StateKind::FixedSnapshot).count(), 1);
        let roundtrip: UnifiedPlan =
            serde_json::from_str(&serde_json::to_string(&unified).unwrap()).unwrap();
        roundtrip.validate().unwrap();
    }

    #[test]
    fn ascend_summary_normalizes_collectives_vendor_ops_and_rejects_side_branch_hccl() {
        let mut summary = AscendPlanSummary {
            target: Target::from_package("ascend910b").unwrap(),
            architecture: "deepseek_v41".into(),
            compute_policy: "w4a8".into(),
            rank_ids: (0..8).collect(),
            max_context: 262_144,
            vocab: 129_280,
            states: vec![StateDescriptor {
                buffer: "kv_k_0".into(),
                kind: StateKind::GrowableShared,
                bytes: 262_144 * 576,
                row_bytes: Some(576),
                tokens_per_row: Some(1),
                circular: false,
                rollback_supported: true,
                address_table_column: Some(0),
            }],
            host_tables: vec![HostTableBinding {
                name: "engram".into(),
                asset: FileIdentity {
                    file: "engram.json".into(),
                    sha256: "0".repeat(64),
                    tensor: None,
                },
            }],
            programs: BTreeMap::from([(
                "decode".into(),
                vec![
                    UnifiedOp::Branch {
                        action: BranchKind::Fork,
                    },
                    UnifiedOp::VendorOp {
                        op: "aclnnGroupedMatmulV5".into(),
                        inputs: vec!["x".into(), "w4".into()],
                        outputs: vec!["y".into()],
                    },
                    UnifiedOp::Branch {
                        action: BranchKind::Switch,
                    },
                    UnifiedOp::Collective {
                        collective: CollectiveKind::AllReduce,
                        input: "y".into(),
                        output: "y".into(),
                        count: 5120,
                        dtype: "bf16".into(),
                    },
                    UnifiedOp::Branch {
                        action: BranchKind::Join,
                    },
                ],
            )]),
        };
        let plan = UnifiedPlan::from_ascend_summary(summary.clone()).unwrap();
        assert_eq!(plan.topology.ranks, 8);

        // Moving the collective onto the side branch (before Switch) must be rejected.
        summary.programs.insert(
            "decode".into(),
            vec![
                UnifiedOp::Branch {
                    action: BranchKind::Fork,
                },
                UnifiedOp::Collective {
                    collective: CollectiveKind::AllReduce,
                    input: "y".into(),
                    output: "y".into(),
                    count: 5120,
                    dtype: "bf16".into(),
                },
                UnifiedOp::Branch {
                    action: BranchKind::Switch,
                },
                UnifiedOp::Kernel {
                    name: "norm".into(),
                },
                UnifiedOp::Branch {
                    action: BranchKind::Join,
                },
            ],
        );
        assert!(UnifiedPlan::from_ascend_summary(summary).is_err());
    }
}
