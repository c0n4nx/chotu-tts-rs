.PHONY: check check-chotu check-sona test clippy fmt build-wasm build-asr-wasm build-web build-asr-web check-asr-parity pack-lexicon fetch-weights fetch-sona-weights demo demo-sona publish-crate

WASM_BINDGEN ?= wasm-bindgen
WASM_OUT_DIR := models/chotu-tts/web/wasm
ASR_WASM_OUT_DIR := models/sona-asr/web/wasm
TARGET_DIR := $(shell cargo metadata --format-version 1 --no-deps | python3 -c "import json,sys; print(json.load(sys.stdin)['target_directory'])")
WASM_TARGET := $(TARGET_DIR)/wasm32-unknown-unknown/release/chotu_tts_core.wasm
ASR_WASM_TARGET := $(TARGET_DIR)/wasm32-unknown-unknown/release/sona_asr_core.wasm

fmt:
	cargo fmt --all -- --check

clippy:
	cargo clippy --workspace --all-targets -- -D warnings
	cargo clippy --target wasm32-unknown-unknown -p chotu-tts-core --features wasm -- -D warnings
	cargo clippy --target wasm32-unknown-unknown -p sona-asr-core --features wasm -- -D warnings

test:
	cargo test --workspace
	cd models/chotu-tts/web && bun test
	cd models/sona-asr/web && bun test

build-wasm:
	RUSTFLAGS="-C target-feature=+simd128 -C panic=abort -C opt-level=s" \
		cargo build --release --target wasm32-unknown-unknown -p chotu-tts-core --features wasm
	mkdir -p $(WASM_OUT_DIR) demo/vendor
	$(WASM_BINDGEN) $(WASM_TARGET) --out-dir $(WASM_OUT_DIR) --target web --no-typescript
	@if command -v wasm-opt >/dev/null 2>&1; then \
		wasm-opt -O3 --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext \
			--strip-debug --strip-producers \
			$(WASM_OUT_DIR)/chotu_tts_core_bg.wasm -o $(WASM_OUT_DIR)/chotu_tts_core_bg.opt.wasm && \
		mv $(WASM_OUT_DIR)/chotu_tts_core_bg.opt.wasm $(WASM_OUT_DIR)/chotu_tts_core_bg.wasm; \
	fi
	cp $(WASM_OUT_DIR)/chotu_tts_core.js $(WASM_OUT_DIR)/chotu_tts_core_bg.wasm demo/vendor/
	ls -lh $(WASM_OUT_DIR)/chotu_tts_core_bg.wasm $(WASM_OUT_DIR)/chotu_tts_core.js

build-asr-wasm:
	RUSTFLAGS="-C target-feature=+simd128 -C panic=abort -C opt-level=3" \
		cargo build --release --target wasm32-unknown-unknown -p sona-asr-core --features wasm
	mkdir -p $(ASR_WASM_OUT_DIR) demo/vendor
	$(WASM_BINDGEN) $(ASR_WASM_TARGET) --out-dir $(ASR_WASM_OUT_DIR) --target web --no-typescript
	@if command -v wasm-opt >/dev/null 2>&1; then \
		wasm-opt -O3 --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext \
			--strip-debug --strip-producers \
			$(ASR_WASM_OUT_DIR)/sona_asr_core_bg.wasm -o $(ASR_WASM_OUT_DIR)/sona_asr_core_bg.opt.wasm && \
		mv $(ASR_WASM_OUT_DIR)/sona_asr_core_bg.opt.wasm $(ASR_WASM_OUT_DIR)/sona_asr_core_bg.wasm; \
	fi
	cp $(ASR_WASM_OUT_DIR)/sona_asr_core.js $(ASR_WASM_OUT_DIR)/sona_asr_core_bg.wasm demo/vendor/
	RUSTFLAGS="-C target-feature=+simd128,+relaxed-simd -C panic=abort -C opt-level=3" \
		cargo build --release --target wasm32-unknown-unknown -p sona-asr-core --features wasm
	$(WASM_BINDGEN) $(ASR_WASM_TARGET) --out-dir $(ASR_WASM_OUT_DIR)/relaxed --target web --no-typescript
	@if command -v wasm-opt >/dev/null 2>&1; then \
		wasm-opt -O3 --enable-simd --enable-relaxed-simd --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext \
			--strip-debug --strip-producers \
			$(ASR_WASM_OUT_DIR)/relaxed/sona_asr_core_bg.wasm -o $(ASR_WASM_OUT_DIR)/sona_asr_core_relaxed_bg.wasm; \
	else \
		cp $(ASR_WASM_OUT_DIR)/relaxed/sona_asr_core_bg.wasm $(ASR_WASM_OUT_DIR)/sona_asr_core_relaxed_bg.wasm; \
	fi
	rm -rf $(ASR_WASM_OUT_DIR)/relaxed
	cp $(ASR_WASM_OUT_DIR)/sona_asr_core_relaxed_bg.wasm demo/vendor/
	ls -lh $(ASR_WASM_OUT_DIR)/sona_asr_core_bg.wasm $(ASR_WASM_OUT_DIR)/sona_asr_core_relaxed_bg.wasm $(ASR_WASM_OUT_DIR)/sona_asr_core.js

build-web:
	cd models/chotu-tts/web && bun install --frozen-lockfile || bun install
	cd models/chotu-tts/web && bun run typecheck && bun run build

build-asr-web:
	cd models/sona-asr/web && bun install --frozen-lockfile || bun install
	cd models/sona-asr/web && bun run typecheck && bun run build

check-chotu:
	cargo clippy -p chotu-tts-core --all-targets -- -D warnings
	cargo clippy --target wasm32-unknown-unknown -p chotu-tts-core --features wasm -- -D warnings
	cargo test -p chotu-tts-core
	cd models/chotu-tts/web && bun run typecheck && bun test && bun run build

check-sona:
	cargo clippy -p sona-asr-core --all-targets -- -D warnings
	cargo clippy --target wasm32-unknown-unknown -p sona-asr-core --features wasm -- -D warnings
	cargo test -p sona-asr-core
	cd models/sona-asr/web && bun run typecheck && bun test && bun run build

check-asr-parity:
	uv run --no-project --with torch --with numpy --with safetensors \
		python3 models/sona-asr/python/export_tzf.py --emit-parity-fixture /tmp/sona_asr_parity
	SONA_ASR_PARITY_DIR=/tmp/sona_asr_parity \
		cargo test -p sona-asr-core --test python_parity -- --nocapture

pack-lexicon:
	python3 models/chotu-tts/python/pack_lexicon.py

fetch-weights:
	mkdir -p demo/models
	curl -fsSL https://huggingface.co/mlpupil/chotu-v03-bilingual-ckpt/resolve/main/wasm/chotu_v0_3_stream_i8.ctts \
		-o demo/models/chotu_v0_3_stream_i8.ctts
	curl -fsSL https://huggingface.co/mlpupil/chotu-v03-bilingual-ckpt/resolve/main/wasm/chotu_v0_3_stream_fp32.ctts \
		-o demo/models/chotu_v0_3_stream_fp32.ctts

demo: build-wasm fetch-weights
	@echo "Serving demo at http://127.0.0.1:8787"
	python3 -m http.server 8787 --directory demo

demo-sona: build-asr-wasm
	@echo "Serving Sona-ASR browser demo at http://127.0.0.1:8787/sona.html"
	python3 -m http.server 8787 --directory demo

check: fmt clippy build-web build-asr-web test

publish-crate:
	cargo publish -p chotu-tts-core
