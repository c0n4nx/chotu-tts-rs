.PHONY: check check-chotu check-tinyasr check-train test clippy fmt build-wasm build-asr-wasm build-all-wasm build-web build-asr-web build-studio studio studio-dev demo demo-tinyasr pack-lexicon fetch-weights publish-crate

WASM_BINDGEN ?= wasm-bindgen
WASM_OUT_DIR := models/chotu-tts/web/wasm
ASR_WASM_OUT_DIR := models/tinyasr/web/wasm
STUDIO_VENDOR := studio/public/vendor
STUDIO_MODELS := studio/public/models
TARGET_DIR := $(shell cargo metadata --format-version 1 --no-deps | bun -e 'const m = JSON.parse(await Bun.stdin.text()); console.log(m.target_directory);')
WASM_TARGET := $(TARGET_DIR)/wasm32-unknown-unknown/release/chotu_tts_core.wasm
ASR_WASM_TARGET := $(TARGET_DIR)/wasm32-unknown-unknown/release/tinyasr_core.wasm

fmt:
	cargo fmt --all -- --check
	cargo fmt --manifest-path models/chotu-tts/train/Cargo.toml -- --check
	cargo fmt --manifest-path models/tinyasr/train/Cargo.toml -- --check

clippy:
	cargo clippy --workspace --all-targets -- -D warnings
	cargo clippy --target wasm32-unknown-unknown -p tensa-zoo-rt --features wasm -- -D warnings
	cargo clippy --target wasm32-unknown-unknown -p chotu-tts-core --features wasm -- -D warnings
	cargo clippy --target wasm32-unknown-unknown -p tinyasr-core --features wasm -- -D warnings

test:
	cargo test --workspace
	cd models/chotu-tts/web && bun test
	cd models/tinyasr/web && bun test

build-wasm:
	RUSTFLAGS="-C target-feature=+simd128 -C panic=abort -C opt-level=s" \
		cargo build --release --target wasm32-unknown-unknown -p chotu-tts-core --features wasm
	mkdir -p $(WASM_OUT_DIR) $(STUDIO_VENDOR)
	$(WASM_BINDGEN) $(WASM_TARGET) --out-dir $(WASM_OUT_DIR) --target web --no-typescript
	@if command -v wasm-opt >/dev/null 2>&1; then \
		wasm-opt -O3 --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext \
			--strip-debug --strip-producers \
			$(WASM_OUT_DIR)/chotu_tts_core_bg.wasm -o $(WASM_OUT_DIR)/chotu_tts_core_bg.opt.wasm && \
		mv $(WASM_OUT_DIR)/chotu_tts_core_bg.opt.wasm $(WASM_OUT_DIR)/chotu_tts_core_bg.wasm; \
	fi
	cp $(WASM_OUT_DIR)/chotu_tts_core.js $(WASM_OUT_DIR)/chotu_tts_core_bg.wasm $(STUDIO_VENDOR)/
	ls -lh $(WASM_OUT_DIR)/chotu_tts_core_bg.wasm $(WASM_OUT_DIR)/chotu_tts_core.js

build-asr-wasm:
	RUSTFLAGS="-C target-feature=+simd128 -C panic=abort -C opt-level=3" \
		cargo build --release --target wasm32-unknown-unknown -p tinyasr-core --features wasm
	mkdir -p $(ASR_WASM_OUT_DIR) $(STUDIO_VENDOR)
	$(WASM_BINDGEN) $(ASR_WASM_TARGET) --out-dir $(ASR_WASM_OUT_DIR) --target web --no-typescript
	@if command -v wasm-opt >/dev/null 2>&1; then \
		wasm-opt -O3 --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext \
			--strip-debug --strip-producers \
			$(ASR_WASM_OUT_DIR)/tinyasr_core_bg.wasm -o $(ASR_WASM_OUT_DIR)/tinyasr_core_bg.opt.wasm && \
		mv $(ASR_WASM_OUT_DIR)/tinyasr_core_bg.opt.wasm $(ASR_WASM_OUT_DIR)/tinyasr_core_bg.wasm; \
	fi
	cp $(ASR_WASM_OUT_DIR)/tinyasr_core.js $(ASR_WASM_OUT_DIR)/tinyasr_core_bg.wasm $(STUDIO_VENDOR)/
	RUSTFLAGS="-C target-feature=+simd128,+relaxed-simd -C panic=abort -C opt-level=3" \
		cargo build --release --target wasm32-unknown-unknown -p tinyasr-core --features wasm
	$(WASM_BINDGEN) $(ASR_WASM_TARGET) --out-dir $(ASR_WASM_OUT_DIR)/relaxed --target web --no-typescript
	@if command -v wasm-opt >/dev/null 2>&1; then \
		wasm-opt -O3 --enable-simd --enable-relaxed-simd --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext \
			--strip-debug --strip-producers \
			$(ASR_WASM_OUT_DIR)/relaxed/tinyasr_core_bg.wasm -o $(ASR_WASM_OUT_DIR)/tinyasr_core_relaxed_bg.wasm; \
	else \
		cp $(ASR_WASM_OUT_DIR)/relaxed/tinyasr_core_bg.wasm $(ASR_WASM_OUT_DIR)/tinyasr_core_relaxed_bg.wasm; \
	fi
	rm -rf $(ASR_WASM_OUT_DIR)/relaxed
	cp $(ASR_WASM_OUT_DIR)/tinyasr_core_relaxed_bg.wasm $(STUDIO_VENDOR)/
	ls -lh $(ASR_WASM_OUT_DIR)/tinyasr_core_bg.wasm $(ASR_WASM_OUT_DIR)/tinyasr_core_relaxed_bg.wasm $(ASR_WASM_OUT_DIR)/tinyasr_core.js

build-all-wasm: build-wasm build-asr-wasm

build-web:
	cd models/chotu-tts/web && bun install --frozen-lockfile || bun install
	cd models/chotu-tts/web && bun run typecheck && bun run build

build-asr-web:
	cd models/tinyasr/web && bun install --frozen-lockfile || bun install
	cd models/tinyasr/web && bun run typecheck && bun run build

build-studio:
	cd studio && bun install --frozen-lockfile || bun install
	cd studio && bun run build

check-chotu:
	cargo clippy -p chotu-tts-core --all-targets -- -D warnings
	cargo clippy --target wasm32-unknown-unknown -p chotu-tts-core --features wasm -- -D warnings
	cargo test -p chotu-tts-core
	cd models/chotu-tts/web && bun run typecheck && bun test && bun run build

check-tinyasr:
	cargo clippy -p tinyasr-core --all-targets -- -D warnings
	cargo clippy --target wasm32-unknown-unknown -p tinyasr-core --features wasm -- -D warnings
	cargo test -p tinyasr-core
	cd models/tinyasr/web && bun run typecheck && bun test && bun run build

check-train:
	cargo clippy --manifest-path models/chotu-tts/train/Cargo.toml --all-targets -- -D warnings
	cargo test --release --manifest-path models/chotu-tts/train/Cargo.toml
	cargo clippy --manifest-path models/tinyasr/train/Cargo.toml --all-targets -- -D warnings
	cargo test --release --manifest-path models/tinyasr/train/Cargo.toml

pack-lexicon:
	bun models/chotu-tts/web/scripts/pack-lexicon.ts

fetch-weights:
	mkdir -p $(STUDIO_MODELS)
	curl -fsSL https://huggingface.co/mlpupil/chotu-v03-bilingual-ckpt/resolve/main/wasm/chotu_v0_3_stream_i8.ctts \
		-o $(STUDIO_MODELS)/chotu_v0_3_stream_i8.ctts
	curl -fsSL https://huggingface.co/mlpupil/chotu-v03-bilingual-ckpt/resolve/main/wasm/chotu_v0_3_stream_fp32.ctts \
		-o $(STUDIO_MODELS)/chotu_v0_3_stream_fp32.ctts

studio: build-all-wasm build-studio
	bun studio/serve.ts

studio-dev:
	cd studio && bun run dev

demo: studio

demo-tinyasr: studio

check: fmt clippy build-web build-asr-web build-studio test

publish-crate:
	cargo publish -p tensa-zoo-rt
	cargo publish -p chotu-tts-core
