use std::fs::File;
use std::path::Path;

use pmetal_gguf::imatrix::IMatrix;
use pmetal_gguf::{GgufBuilder, MetadataValue};
use rustblock_core::{
    compare_quality, diff, estimate_fit, imatrix_weighted_tensors, merge, merge_lora, plan_budget,
    render_chat_template, retarget_tensors, sha256_file, split, transcode, transcode_with_imatrix,
    validate_metadata, BudgetRequest, ConvertOptions, FitRequest, Gguf, Hardware, ImportanceMatrix,
    LoraError, Target, VerifyMode,
};

fn build_model(path: &Path) {
    let mut builder = GgufBuilder::new();
    builder.add_metadata(
        "general.architecture",
        MetadataValue::String("llama".to_string()),
    );
    builder.add_metadata("llama.block_count", MetadataValue::Uint32(2));
    builder.add_metadata("llama.embedding_length", MetadataValue::Uint32(64));
    builder.add_metadata("llama.attention.head_count", MetadataValue::Uint32(4));
    builder.add_metadata("llama.attention.head_count_kv", MetadataValue::Uint32(2));
    builder.add_metadata("llama.context_length", MetadataValue::Uint32(2048));
    builder.add_f32_tensor(
        "a.weight",
        vec![8],
        vec![1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0],
    );
    builder.add_f32_tensor(
        "b.weight",
        vec![8],
        vec![0.5, 0.25, -0.25, 0.75, -0.75, 1.5, -1.5, 2.5],
    );
    let mut file = File::create(path).unwrap();
    builder.write(&mut file).unwrap();
    file.sync_all().unwrap();
}

fn build_lora_adapter(path: &Path, architecture: &str) {
    let mut builder = GgufBuilder::new();
    builder.add_metadata(
        "general.architecture",
        MetadataValue::String(architecture.to_string()),
    );
    builder.add_metadata("general.type", MetadataValue::String("adapter".to_string()));
    builder.add_metadata("adapter.type", MetadataValue::String("lora".to_string()));
    builder.add_f32_tensor("blk.0.attn_q.weight.lora_a", vec![2, 4], vec![0.0; 8]);
    builder.add_f32_tensor("blk.0.attn_q.weight.lora_b", vec![4, 2], vec![0.0; 8]);
    let mut file = File::create(path).unwrap();
    builder.write(&mut file).unwrap();
    file.sync_all().unwrap();
}

fn build_metadata_model(path: &Path, extra: &[(&str, MetadataValue)]) {
    let mut builder = GgufBuilder::new();
    builder.add_metadata(
        "general.architecture",
        MetadataValue::String("llama".to_string()),
    );
    builder.add_metadata("llama.block_count", MetadataValue::Uint32(2));
    builder.add_metadata("llama.embedding_length", MetadataValue::Uint32(64));
    builder.add_metadata("llama.attention.head_count", MetadataValue::Uint32(4));
    builder.add_metadata("llama.attention.head_count_kv", MetadataValue::Uint32(2));
    for (key, value) in extra {
        builder.add_metadata(*key, value.clone());
    }
    builder.add_f32_tensor("a.weight", vec![8], vec![1.0; 8]);
    let mut file = File::create(path).unwrap();
    builder.write(&mut file).unwrap();
    file.sync_all().unwrap();
}

#[test]
fn detects_lora_metadata_and_rejects_regular_models_as_adapters() {
    let dir = tempfile::tempdir().unwrap();
    let adapter = dir.path().join("adapter.gguf");
    let base = dir.path().join("base.gguf");
    let output = dir.path().join("merged.gguf");
    build_lora_adapter(&adapter, "llama");
    build_model(&base);

    let parsed = Gguf::open(&adapter).unwrap();
    assert!(parsed.is_lora_adapter());
    assert_eq!(parsed.architecture().as_deref(), Some("llama"));
    assert!(!Gguf::open(&base).unwrap().is_lora_adapter());

    let error = merge_lora(&base, &base, &output, 1.0, false).unwrap_err();
    assert!(matches!(error, LoraError::NotLora));
}

#[test]
fn lora_merge_detects_a_peft_adapter_before_requiring_the_merge_tool() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base.gguf");
    let adapter = dir.path().join("peft-adapter");
    let output = dir.path().join("merged.gguf");
    build_model(&base);
    std::fs::create_dir_all(&adapter).unwrap();
    std::fs::write(
        adapter.join("adapter_config.json"),
        r#"{"peft_type":"LORA","r":2,"lora_alpha":4,"use_dora":true}"#,
    )
    .unwrap();
    std::fs::write(adapter.join("adapter_model.safetensors"), b"").unwrap();

    let error = merge_lora(&base, &adapter, &output, 1.0, false).unwrap_err();
    assert!(matches!(error, LoraError::Peft(_)), "{error}");
    assert!(error.to_string().contains("DoRA"), "{error}");
}

#[test]
fn lora_merge_rejects_an_architecture_mismatch_before_running_a_tool() {
    let dir = tempfile::tempdir().unwrap();
    let adapter = dir.path().join("adapter.gguf");
    let base = dir.path().join("base.gguf");
    let output = dir.path().join("merged.gguf");
    build_lora_adapter(&adapter, "qwen2");
    build_model(&base);

    let error = merge_lora(&base, &adapter, &output, 1.0, false).unwrap_err();
    assert!(matches!(error, LoraError::ArchitectureMismatch { .. }));
}

#[test]
fn quality_fit_and_ops_work_on_a_real_gguf() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("source.gguf");
    let output = dir.path().join("output.gguf");
    build_model(&source);

    transcode(
        &source,
        &output,
        Target::F16,
        ConvertOptions {
            force: true,
            dry_run: false,
            verify: VerifyMode::Structure,
            allow_requantize: true,
        },
        None,
    )
    .unwrap();

    let report = compare_quality(&source, &output, None).unwrap();
    assert_eq!(report.tensors.len(), 2);
    assert!(report.mean_snr_db > 60.0);
    assert!(report.mean_cosine > 0.9999);

    let fit = estimate_fit(
        &output,
        FitRequest {
            context: Some(128),
            overhead_bytes: 0,
            ..FitRequest::default()
        },
    )
    .unwrap();
    assert!(fit.weights_bytes > 0);
    assert!(fit.kv_cache_bytes > 0);

    let shards = split(&output, &dir.path().join("shards"), 16, true).unwrap();
    assert!(shards.len() >= 2);
    let merged = dir.path().join("merged.gguf");
    merge(&shards, &merged, true, false).unwrap();
    let report = diff(&output, &merged).unwrap();
    assert!(report.tensor_changes.is_empty());
    assert!(report.tensors_only_in_a.is_empty());
    assert!(report.tensors_only_in_b.is_empty());
    assert_eq!(sha256_file(&output).unwrap(), sha256_file(&merged).unwrap());

    let plan = plan_budget(
        &output,
        BudgetRequest {
            budget_bytes: Some(1 << 40),
            context: 128,
            overhead_bytes: 0,
            hardware: None,
        },
    )
    .unwrap();
    assert_eq!(plan.candidates.len(), 12);
    assert_eq!(plan.selected, Target::F16);
    assert!(plan.selected_total_bytes > 0);

    let hardware_plan = plan_budget(
        &output,
        BudgetRequest {
            budget_bytes: None,
            context: 128,
            overhead_bytes: 0,
            hardware: Some(Hardware {
                ram_bytes: Some(1 << 40),
                vram_bytes: None,
            }),
        },
    )
    .unwrap();
    assert_eq!(hardware_plan.selected, Target::F16);

    let hardware_small = plan_budget(
        &output,
        BudgetRequest {
            budget_bytes: None,
            context: 128,
            overhead_bytes: 0,
            hardware: Some(Hardware {
                ram_bytes: Some(1),
                vram_bytes: None,
            }),
        },
    )
    .unwrap();
    let hardware_smallest = hardware_small
        .candidates
        .iter()
        .min_by_key(|candidate| candidate.total_bytes)
        .unwrap();
    assert_eq!(hardware_small.selected, hardware_smallest.target);

    let tight = plan_budget(
        &output,
        BudgetRequest {
            budget_bytes: Some(1),
            context: 128,
            overhead_bytes: 0,
            hardware: None,
        },
    )
    .unwrap();
    let smallest = tight
        .candidates
        .iter()
        .min_by_key(|candidate| candidate.total_bytes)
        .unwrap();
    assert_eq!(tight.selected, smallest.target);
    assert_eq!(tight.selected_total_bytes, smallest.total_bytes);
}

#[test]
fn fit_handles_sliding_mla_and_ssm_metadata() {
    let dir = tempfile::tempdir().unwrap();
    let sliding = dir.path().join("sliding.gguf");
    build_metadata_model(
        &sliding,
        &[
            (
                "llama.attention.head_count_kv",
                MetadataValue::Array(vec![MetadataValue::Uint32(2), MetadataValue::Uint32(2)]),
            ),
            (
                "llama.attention.key_length",
                MetadataValue::Array(vec![MetadataValue::Uint32(8), MetadataValue::Uint32(8)]),
            ),
            (
                "llama.attention.value_length",
                MetadataValue::Array(vec![MetadataValue::Uint32(8), MetadataValue::Uint32(8)]),
            ),
            ("llama.attention.sliding_window", MetadataValue::Uint32(32)),
            (
                "llama.attention.sliding_window_pattern",
                MetadataValue::Array(vec![MetadataValue::Uint32(1), MetadataValue::Uint32(0)]),
            ),
        ],
    );
    let fit = estimate_fit(
        &sliding,
        FitRequest {
            context: Some(128),
            overhead_bytes: 0,
            ..FitRequest::default()
        },
    )
    .unwrap();
    assert!(fit.dense_kv_bytes > 0);
    assert!(fit.sliding_kv_bytes > 0);
    assert!(fit.sliding_kv_bytes < fit.dense_kv_bytes);

    let mla = dir.path().join("mla.gguf");
    build_metadata_model(
        &mla,
        &[
            ("llama.attention.kv_lora_rank", MetadataValue::Uint32(16)),
            ("llama.attention.qk_rope_head_dim", MetadataValue::Uint32(8)),
        ],
    );
    let fit = estimate_fit(
        &mla,
        FitRequest {
            context: Some(128),
            overhead_bytes: 0,
            ..FitRequest::default()
        },
    )
    .unwrap();
    assert!(fit.mla_kv_bytes > 0);
    assert_eq!(fit.dense_kv_bytes, 0);
    assert_eq!(fit.sliding_kv_bytes, 0);

    let ssm = dir.path().join("ssm.gguf");
    build_metadata_model(
        &ssm,
        &[
            ("llama.ssm.inner_size", MetadataValue::Uint32(64)),
            ("llama.ssm.state_size", MetadataValue::Uint32(16)),
            ("llama.ssm.conv_kernel", MetadataValue::Uint32(4)),
            ("llama.ssm.time_step_rank", MetadataValue::Uint32(8)),
        ],
    );
    let fit = estimate_fit(
        &ssm,
        FitRequest {
            context: Some(128),
            overhead_bytes: 0,
            ..FitRequest::default()
        },
    )
    .unwrap();
    assert!(fit.ssm_state_bytes > 0);
}

#[test]
fn legacy_imatrix_selects_high_importance_tensors() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.imatrix");
    let mut raw = IMatrix::new();
    raw.insert("a.weight".to_string(), vec![10.0; 8], 1);
    raw.insert("b.weight".to_string(), vec![1.0; 8], 1);
    raw.save(&path).unwrap();

    let matrix = ImportanceMatrix::load(&path).unwrap();
    let gguf = rustblock_core::Gguf::open(&dir.path().join("missing.gguf"));
    assert!(gguf.is_err());

    let tensors = [
        rustblock_core::TensorInfo {
            name: "a.weight".to_string(),
            dims: vec![8],
            ty: 0,
            offset: 0,
            type_pos: 0,
            offset_pos: 0,
            size: Some(32),
        },
        rustblock_core::TensorInfo {
            name: "b.weight".to_string(),
            dims: vec![8],
            ty: 0,
            offset: 32,
            type_pos: 0,
            offset_pos: 0,
            size: Some(32),
        },
    ];
    let overrides = matrix.type_overrides(&tensors, Target::Q2K, 0.5).unwrap();
    assert_eq!(overrides.len(), 1);
}

#[test]
fn ollama_handoff_writes_a_modelfile_without_running_anything() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model.gguf");
    std::fs::write(&model, b"placeholder").unwrap();
    let report = rustblock_core::install_ollama(
        &model,
        "rustblock-test",
        &dir.path().join("runtime"),
        false,
    )
    .unwrap();
    let text = std::fs::read_to_string(report.instructions).unwrap();
    assert!(text.contains("FROM"));
    assert!(text.contains("model.gguf"));
}

#[test]
fn metadata_validation_accepts_a_balanced_template_and_valid_rope() {
    let dir = tempfile::tempdir().unwrap();
    let valid = dir.path().join("valid.gguf");
    build_metadata_model(
        &valid,
        &[
            (
                "tokenizer.chat_template",
                MetadataValue::String(
                    "{% for message in messages %}{% if message['role'] == 'user' %}{{ message['content'] }}{% endif %}{% endfor %}"
                        .to_string(),
                ),
            ),
            ("llama.rope.freq_base", MetadataValue::Uint32(10_000)),
            ("llama.rope.scaling.type", MetadataValue::String("linear".into())),
            ("llama.rope.scaling.factor", MetadataValue::Float32(2.0)),
            ("llama.rope.dimension_count", MetadataValue::Uint32(16)),
        ],
    );
    let report = validate_metadata(&valid).unwrap();
    assert!(report.is_ok(), "unexpected issues: {:?}", report.issues);
}

#[test]
fn metadata_validation_reports_bad_template_and_rope() {
    let dir = tempfile::tempdir().unwrap();
    let invalid = dir.path().join("invalid.gguf");
    build_metadata_model(
        &invalid,
        &[
            (
                "tokenizer.chat_template",
                MetadataValue::String("{% if message %}{{ message['content'] }}".to_string()),
            ),
            ("llama.rope.freq_base", MetadataValue::Uint32(0)),
            (
                "llama.rope.scaling.type",
                MetadataValue::String("unknown".into()),
            ),
            ("llama.rope.scaling.factor", MetadataValue::Float32(0.0)),
        ],
    );
    let report = validate_metadata(&invalid).unwrap();
    assert!(!report.is_ok());
    assert!(report
        .issues
        .iter()
        .any(|issue| issue.key == "tokenizer.chat_template"));
    assert!(report
        .issues
        .iter()
        .any(|issue| issue.key == "llama.rope.freq_base"));
    assert!(report
        .issues
        .iter()
        .any(|issue| issue.key == "llama.rope.scaling.type"));
}

#[test]
fn metadata_validation_checks_rope_pairs_and_head_bound() {
    let dir = tempfile::tempdir().unwrap();
    let odd = dir.path().join("odd-rope.gguf");
    build_metadata_model(
        &odd,
        &[("llama.rope.dimension_count", MetadataValue::Uint32(15))],
    );
    let report = validate_metadata(&odd).unwrap();
    assert!(report
        .issues
        .iter()
        .any(|issue| issue.key == "llama.rope.dimension_count" && issue.message.contains("even")));

    // Default fixture: embedding 64 / 4 heads = 16 dimensions per head.
    let too_large = dir.path().join("large-rope.gguf");
    build_metadata_model(
        &too_large,
        &[("llama.rope.dimension_count", MetadataValue::Uint32(32))],
    );
    let report = validate_metadata(&too_large).unwrap();
    assert!(report.issues.iter().any(
        |issue| issue.key == "llama.rope.dimension_count" && issue.message.contains("exceeds")
    ));

    let explicit = dir.path().join("explicit-key-length.gguf");
    build_metadata_model(
        &explicit,
        &[
            ("llama.rope.dimension_count", MetadataValue::Uint32(64)),
            ("llama.attention.key_length", MetadataValue::Uint32(128)),
        ],
    );
    let report = validate_metadata(&explicit).unwrap();
    assert!(report.is_ok(), "unexpected issues: {:?}", report.issues);
}

#[test]
fn imatrix_weights_reach_iq4_xs_quantizer_and_are_reported() {
    use std::collections::BTreeMap;

    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("source.gguf");
    let weighted = dir.path().join("weighted-iq4-xs.gguf");
    let plain = dir.path().join("plain-iq4-xs.gguf");
    let mut builder = GgufBuilder::new();
    builder.add_metadata(
        "general.architecture",
        MetadataValue::String("llama".to_string()),
    );
    let values: Vec<f32> = (0..512)
        .map(|i| ((i as f32 * 0.011).sin() * 2.0) + (i as f32 * 0.0005))
        .collect();
    // GgufBuilder takes dimensions outermost first and writes them reversed
    // into the GGUF header, so the stored row length is 256.
    builder.add_f32_tensor("w", vec![2, 256], values);
    let mut file = File::create(&source).unwrap();
    builder.write(&mut file).unwrap();
    file.sync_all().unwrap();

    let weights: Vec<f32> = (0..256).map(|i| 1.0 + i as f32 * 0.01).collect();
    let mut data = BTreeMap::new();
    data.insert("w".to_string(), weights);
    let matrix = ImportanceMatrix {
        data,
        ncalls: BTreeMap::new(),
        dataset: None,
    };

    let options = ConvertOptions {
        verify: VerifyMode::Full,
        ..Default::default()
    };
    transcode_with_imatrix(
        &source,
        &weighted,
        Target::Iq4Xs,
        options,
        &[],
        &matrix,
        0.0,
        None,
    )
    .unwrap();
    transcode(&source, &plain, Target::Iq4Xs, options, None).unwrap();

    let reported = imatrix_weighted_tensors(&source, Target::Iq4Xs, &[], &matrix).unwrap();
    assert_eq!(reported, vec!["w".to_string()]);
    let g = Gguf::open(&weighted).unwrap();
    assert_eq!(g.tensors[0].ty, 23);

    let quality = compare_quality(&source, &weighted, Some(&matrix)).unwrap();
    assert!(quality.weighted_snr_db.is_some());
    assert!(quality.meets_snr(5.0));
    assert!(!quality.meets_snr(1_000_000.0));
}

#[test]
fn metadata_validation_compiles_jinja_expressions() {
    let dir = tempfile::tempdir().unwrap();
    let invalid = dir.path().join("invalid-expression.gguf");
    build_metadata_model(
        &invalid,
        &[(
            "tokenizer.chat_template",
            MetadataValue::String("{{ message['content' | }}".into()),
        )],
    );
    let report = validate_metadata(&invalid).unwrap();
    assert!(report
        .issues
        .iter()
        .any(|issue| issue.key == "tokenizer.chat_template"
            && issue.message.contains("Jinja syntax error")));
}

#[test]
fn chat_template_renders_with_a_real_context() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("chat.gguf");
    build_metadata_model(
        &model,
        &[(
            "tokenizer.chat_template",
            MetadataValue::String(
                "{% for message in messages %}<{{ message.role }}>{{ message.content }}</{{ message.role }}>{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}"
                    .to_string(),
            ),
        )],
    );
    let context = serde_json::json!({
        "messages": [
            { "role": "user", "content": "Hello" }
        ],
        "add_generation_prompt": true
    });
    let rendered = render_chat_template(&model, &context).unwrap();
    assert_eq!(rendered, "<user>Hello</user><assistant>");
}

#[test]
fn retarget_rewrites_one_tensor_and_copies_the_rest() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("source.gguf");
    let output = dir.path().join("edited.gguf");
    build_model(&source);

    let report = retarget_tensors(
        &source,
        &output,
        &[("a.weight".to_string(), Target::F16)],
        None,
    )
    .unwrap();
    assert_eq!(report.tensors_total, 2);
    assert_eq!(
        report.new_file_size,
        std::fs::metadata(&output).unwrap().len()
    );

    let before = Gguf::open(&source).unwrap();
    let after = Gguf::open(&output).unwrap();
    let edited = after.tensors.iter().find(|t| t.name == "a.weight").unwrap();
    let copied = after.tensors.iter().find(|t| t.name == "b.weight").unwrap();
    assert_eq!(edited.ty, 1, "a.weight should be F16");
    assert_eq!(edited.size, Some(16));
    assert_eq!(copied.ty, 0, "b.weight should stay F32");
    assert_eq!(copied.size, Some(32));
    assert_eq!(after.file_type, before.file_type);
    assert_eq!(
        after.prism_metadata_signature(),
        before.prism_metadata_signature()
    );

    let quality = compare_quality(&source, &output, None).unwrap();
    assert_eq!(quality.tensors.len(), 2);
    assert!(quality.mean_snr_db > 40.0, "SNR {}", quality.mean_snr_db);

    let error = retarget_tensors(
        &source,
        &output,
        &[("a.weight".to_string(), Target::F16)],
        None,
    )
    .unwrap_err();
    assert!(error.to_string().contains("already exists"));
}
