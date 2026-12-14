//! Selected Ollama cases, adapted under MIT; see fixtures/ollama/LICENSE and cases.json.
use serde_json::Value;
use std::sync::OnceLock;

pub(crate) fn ollama() -> &'static Value {
    static CASES: OnceLock<Value> = OnceLock::new();
    CASES.get_or_init(|| {
        serde_json::from_str(include_str!("../../../fixtures/ollama/cases.json")).unwrap()
    })
}

#[test]
fn unified_plan_rust_serialization_matches_authoritative_json_schema() {
    use orinfer_engine::{
        backend::Target,
        state::{StateDescriptor, StateKind},
        unified::{
            AscendPlanSummary, BranchKind, CollectiveKind, HostTableBinding,
            UNIFIED_PLAN_SCHEMA_VERSION, UnifiedOp, UnifiedPlan,
        },
    };
    use std::collections::BTreeMap;

    let schema: Value = serde_json::from_str(orinfer_engine::UNIFIED_PLAN_SCHEMA).unwrap();
    let validator = jsonschema::options().offline().build(&schema).unwrap();

    let ascend = UnifiedPlan::from_ascend_summary(AscendPlanSummary {
        target: Target::from_package("ascend910b").unwrap(),
        architecture: "deepseek_v41".into(),
        compute_policy: "w4a8".into(),
        rank_ids: (0..8).collect(),
        max_context: 262_144,
        vocab: 129_280,
        states: vec![
            StateDescriptor {
                buffer: "kv_k_0".into(),
                kind: StateKind::GrowableShared,
                bytes: 262_144 * 576,
                row_bytes: Some(576),
                tokens_per_row: Some(1),
                circular: false,
                rollback_supported: true,
                address_table_column: Some(0),
            },
            StateDescriptor {
                buffer: "mtp_ring".into(),
                kind: StateKind::FixedSnapshot,
                bytes: 4096,
                row_bytes: None,
                tokens_per_row: None,
                circular: true,
                rollback_supported: true,
                address_table_column: None,
            },
        ],
        host_tables: vec![HostTableBinding {
            name: "engram".into(),
            asset: orinfer_engine::artifact::FileIdentity {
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
    })
    .unwrap();
    assert_eq!(ascend.schema_version, UNIFIED_PLAN_SCHEMA_VERSION);
    let encoded = serde_json::to_value(&ascend).unwrap();
    assert!(
        validator.is_valid(&encoded),
        "UnifiedPlan failed JSON Schema validation: {:?}",
        validator.iter_errors(&encoded).collect::<Vec<_>>()
    );
}
