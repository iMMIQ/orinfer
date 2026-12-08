//! Ignored diagnostics: opt-in NVTX/NCU profiling for vision and decode chains.
use super::*;
use crate::execution::Invocation;
use serde_json::json;
use std::cell::RefCell;

thread_local! {
    static MARKS: RefCell<Option<Vec<(&'static str, Instant)>>> = const { RefCell::new(None) };
}
pub(super) fn mark(name: &'static str) {
    MARKS.with(|m| {
        if let Some(m) = m.borrow_mut().as_mut() {
            m.push((name, Instant::now()));
        }
    });
}
fn median(values: &[f64]) -> f64 {
    let mut values = values.to_vec();
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn row_invocations(model: &ModelRuntime, program: &str, rows: usize) -> Result<Vec<Invocation>> {
    let operations = &model.manifest.programs[program];
    if let Some(template) = model
        .manifest
        .row_execution
        .as_ref()
        .filter(|s| s.programs.contains(program))
    {
        template.specialize(
            program,
            operations,
            &model.manifest.dynamic_batch_kernels,
            rows,
        )
    } else {
        Ok(operations
            .iter()
            .cloned()
            .map(|operation| Invocation {
                operation,
                sequence: None,
                launch: None,
                views: BTreeMap::new(),
            })
            .collect())
    }
}

fn profile_native_ncu(model: &mut ModelRuntime, plan: &[Invocation]) {
    // SAFETY: The library stays loaded until all synchronous NVTX calls end.
    unsafe {
        let library = libloading::Library::new("libnvToolsExt.so.1").unwrap();
        let push = library
            .get::<unsafe extern "C" fn(*const std::ffi::c_char) -> i32>(b"nvtxRangePushA\0")
            .unwrap();
        let pop = library
            .get::<unsafe extern "C" fn() -> i32>(b"nvtxRangePop\0")
            .unwrap();
        crate::backend::cuda::check(
            cudarc::driver::sys::cuProfilerStart(),
            "profile decode chain",
        )
        .unwrap();
        for (index, operation) in plan.iter().enumerate() {
            let label = match &operation.operation {
                crate::model::Operation::Kernel { name } => name.clone(),
                _ => "copy".to_owned(),
            };
            let label =
                std::ffi::CString::new(format!("{index:04}|{}", label.replace('/', "|"))).unwrap();
            push(label.as_ptr());
            let launched = model.execution.execute_batch(
                vec![],
                std::slice::from_ref(operation),
                false,
                false,
            );
            pop();
            launched.unwrap();
        }
        model.execution.sync().unwrap();
        crate::backend::cuda::check(
            cudarc::driver::sys::cuProfilerStop(),
            "stop decode chain profile",
        )
        .unwrap();
    }
}

#[test]
#[ignore = "Real vision encoder plan; requires images and exclusive GPU experiment lock"]
fn profile_vision_stages() {
    let fixture: serde_json::Value = crate::model::read(&std::path::PathBuf::from(
        std::env::var("ORINFER_BATCH_FIXTURE").unwrap(),
    ))
    .unwrap();
    let output = std::path::PathBuf::from(fixture["output"].as_str().unwrap());
    assert!(!output.exists());
    let sources: Vec<GenerationInput> = serde_json::from_value(fixture["cases"].clone()).unwrap();
    let mut model = ModelRuntime::load_with_options(
        std::path::Path::new(fixture["model"].as_str().unwrap()),
        LoadOptions {
            cuda_graph: crate::execution::CudaGraphMode::DecodeOnly,
            prefix_cache_bytes: 0,
            mtp_drafts: Some(0),
            ..LoadOptions::default()
        },
    )
    .unwrap();
    let vision = model
        .manifest
        .vision
        .clone()
        .expect("Vision model required");
    let mut seen = BTreeSet::new();
    let mut rows = vec![];
    for (case, source) in sources.into_iter().enumerate() {
        for (index, image) in source.images.into_iter().enumerate() {
            if !seen.insert((image.grid_height, image.grid_width)) {
                continue;
            }
            let patches = image.grid_height * image.grid_width;
            let tokens = std::iter::once(vision.vision_start_token_id)
                .chain(std::iter::repeat_n(vision.image_token_id, patches / 4))
                .chain([vision.vision_end_token_id])
                .collect::<Vec<_>>();
            model.execution.prepare_reference_sequence().unwrap();
            model.prepare_visual(&tokens, &[image], &|| false).unwrap();
            let program = vision
                .plans
                .iter()
                .filter(|p| p.patches >= patches && p.min_patches <= patches)
                .min_by_key(|p| p.patches)
                .expect("Image must fit a native vision plan")
                .program
                .clone();
            let plan = row_invocations(&model, &program, patches).unwrap();
            if fixture["ncu"].as_bool() == Some(true) {
                profile_native_ncu(&mut model, &plan);
                rows.push(json!({"case":case,"image":index,"patches":patches,
                    "program":program,"operations":plan}));
            } else {
                let hot = model.execution.profile_invocations_hot(&plan, 8).unwrap();
                let trials = model.execution.profile_graph_operations(&plan).unwrap();
                rows.push(json!({"case":case,"image":index,"patches":patches,
                    "program":program,"operations":plan,
                    "hot_graph_median_ms":median(&hot[1..].iter().map(|&v|f64::from(v)).collect::<Vec<_>>()),
                    "instrumented_gpu_median_ms":median(&trials.iter().map(|t|t.iter().map(|x|f64::from(*x)).sum()).collect::<Vec<_>>()),
                    "operation_median_ms":(0..plan.len()).map(|i|median(&trials.iter().map(|t|f64::from(t[i])).collect::<Vec<_>>())).collect::<Vec<_>>() }));
            }
            std::fs::write(&output, serde_json::to_vec_pretty(&json!({"rows":rows,
                "fingerprint":model.stats.manifest_sha256,
                "scope":"Real normalized image patches through the complete native vision encoder. Instrumented GPU graph, excluding image preprocessing, feature copies and text generation; not API latency or quality acceptance."})).unwrap()).unwrap();
        }
    }
    assert!(!rows.is_empty(), "Fixture requires at least one image");
}

#[test]
#[ignore = "Full native decode plan; requires real model and exclusive GPU experiment lock"]
fn profile_decode_chain() {
    let fixture: serde_json::Value = crate::model::read(&std::path::PathBuf::from(
        std::env::var("ORINFER_BATCH_FIXTURE").unwrap(),
    ))
    .unwrap();
    let output = std::path::PathBuf::from(fixture["output"].as_str().unwrap());
    assert!(!output.exists());
    let mut source: GenerationInput = serde_json::from_value(fixture["cases"][0].clone()).unwrap();
    source.max_new_tokens = 256;
    let mut model = ModelRuntime::load_with_options(
        std::path::Path::new(fixture["model"].as_str().unwrap()),
        LoadOptions {
            cuda_graph: crate::execution::CudaGraphMode::DecodeOnly,
            prefix_cache_bytes: 0,
            mtp_drafts: Some(0),
            ..LoadOptions::default()
        },
    )
    .unwrap();
    let mut request = model.start_request(source, &|| false).unwrap();
    let options = scheduler::Options::default();
    while request.prefilling {
        model
            .advance_requests(&mut [&mut request], &options)
            .unwrap();
    }
    let mut wall_ms = vec![];
    let mut tokens = vec![];
    for iteration in 0..24 {
        let started = Instant::now();
        let steps = model
            .advance_requests(&mut [&mut request], &options)
            .unwrap();
        let elapsed = started.elapsed().as_secs_f64() * 1000.;
        assert_eq!(steps.iter().map(|s| s.tokens.len()).sum::<usize>(), 1);
        tokens.extend(steps.into_iter().flat_map(|s| s.tokens));
        if iteration >= 8 {
            wall_ms.push(elapsed);
        }
    }
    let segments = model
        .prepare_batch_inputs(&mut [&mut request], &[(0, 1)])
        .unwrap();
    let plan = model.batch_plans.batch_plan(&segments).unwrap();
    model.execution.sync().unwrap();
    let mut result = json!({
        "model": fixture["model"], "fingerprint": model.stats.manifest_sha256,
        "wall_median_ms": median(&wall_ms),
        "decode_tps": 1000. * wall_ms.len() as f64 / wall_ms.iter().sum::<f64>(),
        "tokens": tokens, "operations": plan,
        "scope": "Normal scheduler, MTP off, 8 warm and 16 measured autoregressive steps. GPU diagnostics below replay the actual native batch plan; their changed states are discarded. Per-operation timing and NCU instrumentation are not request performance."
    });
    if fixture["ncu"].as_bool() == Some(true) {
        profile_native_ncu(&mut model, &plan);
    } else {
        let times = model.execution.profile_invocations_hot(&plan, 8).unwrap();
        result["hot_graph_median_ms"] = json!(median(
            &times[1..].iter().map(|&v| f64::from(v)).collect::<Vec<_>>()
        ));
        let trials = model.execution.profile_graph_operations(&plan).unwrap();
        result["operation_median_ms"] = json!(
            (0..plan.len())
                .map(|i| median(&trials.iter().map(|t| f64::from(t[i])).collect::<Vec<_>>()))
                .collect::<Vec<_>>()
        );
    }
    model.finish_request(&mut request, false).unwrap();
    std::fs::write(output, serde_json::to_vec_pretty(&result).unwrap()).unwrap();
}
