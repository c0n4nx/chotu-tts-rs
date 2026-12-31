//! Pure-Rust GPU Zapformer v10 & Zipformer v9a + TDT + CTC + 4D-VQ QAT ASR trainer powered by
//! `tensa 0.20.1`.
//!
//! Shares exact feature extraction (`Fbank`), archive serialization (`TzfWriter`), and clean-room
//! inference verification (`TinyAsrEngine`) directly with `tinyasr-core` for zero train-serve
//! drift across `TZF7` (FP32 / INT4g64+INT8) and `TZF8` (2-bit 4D-VQ / 3-bit 4D-RVQ + tied head +
//! dynamic `encoder_embed` channels).
#![forbid(unsafe_code)]

pub mod config;
pub mod export;
pub mod model;
pub mod prune;
pub mod train;
pub mod zipformer;

pub use config::{
    QatMode, QuantizationRecipeConfig, TrainingRecipeConfig, ZapformerModelConfig,
    ZapformerTrainConfig,
};
pub use export::{
    ExportFormat, ExportReport, TzfExportOptions, export_model_to_tzf, export_model_to_tzf_bytes,
    verify_tzf_reload,
};
pub use model::{
    QatSpec, VqCodebookPair, ZapformerForwardOutput, ZapformerJointOutput, ZapformerModel,
    classify_tensor_quant, kmeans_4d,
};
pub use prune::{OfficialPruneScheme, prune_official_tinyasr};
pub use train::{
    AsrBatch, AsrSample, AsrVocab, FbankMmapDataset, SmokeTestReport, TeacherEncCache, TrainReport,
    apply_real_mic_augment, build_pruned_tdt_offsets, f16_to_f32, load_asr_checkpoint,
    load_fbank_mmap_dataset, load_manifest_jsonl, lr_scale, run_smoke_test, save_asr_checkpoint,
    train_zapformer, train_zapformer_mmap,
};
pub use zipformer::{
    ZipformerJointOutput, ZipformerTrainConfig, ZipformerV9aConfig, ZipformerV9aModel,
    classify_zipformer_quant, export_zipformer_to_tzf, export_zipformer_to_tzf_bytes,
    load_zipformer_checkpoint, run_zipformer_smoke_test, save_zipformer_checkpoint,
    train_zipformer_mmap,
};
