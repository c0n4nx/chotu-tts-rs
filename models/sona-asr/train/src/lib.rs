//! Pure-Rust GPU Zapformer v10 + TDT + CTC + 4D-VQ QAT ASR trainer powered by `tensa 0.20.0`.
//!
//! Shares exact feature extraction (`Fbank`), archive serialization (`TzfWriter`), and clean-room
//! inference verification (`SonaAsrEngine`) directly with `sona-asr-core` for zero train-serve
//! drift across `TZF7` (FP32 / INT4g64+INT8) and `TZF8` (2-bit 4D-VQ / 3-bit 4D-RVQ + tied head +
//! dynamic `encoder_embed` channels).
#![forbid(unsafe_code)]

pub mod config;
pub mod export;
pub mod model;
pub mod train;

pub use config::{
    QatMode, QuantizationRecipeConfig, TrainingRecipeConfig, ZapformerModelConfig,
    ZapformerTrainConfig,
};
pub use export::{
    ExportFormat, ExportReport, TzfExportOptions, export_model_to_tzf, export_model_to_tzf_bytes,
    verify_tzf_reload,
};
pub use model::{
    QatSpec, VqCodebookPair, ZapformerForwardOutput, ZapformerModel, classify_tensor_quant,
    kmeans_4d,
};
pub use train::{
    AsrBatch, AsrSample, AsrVocab, FbankMmapDataset, SmokeTestReport, TeacherEncCache, TrainReport,
    apply_real_mic_augment, build_pruned_tdt_offsets, f16_to_f32, load_asr_checkpoint,
    load_fbank_mmap_dataset, load_manifest_jsonl, lr_scale, run_smoke_test, save_asr_checkpoint,
    train_zapformer, train_zapformer_mmap,
};
