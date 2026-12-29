.PHONY: check test clippy fmt build-wasm build-web pack-lexicon fetch-weights demo publish-crate

WASM_BINDGEN ?= wasm-bindgen
WASM_OUT_DIR := packages/chotu-tts-web/wasm
TARGET_DIR := $(shell cargo metadata --format-version 1 --no-deps | python3 -c "import json,sys; print(json.load(sys.stdin)['target_directory'])")
WASM_TARGET := $(TARGET_DIR)/wasm32-unknown-unknown/release/chotu_tts_core.wasm

fmt:
	cargo fmt --all -- --check

clippy:
	cargo clippy --workspace --all-targets -- -D warnings
	cargo clippy --target wasm32-unknown-unknown -p chotu-tts-core --features wasm -- -D warnings

test:
	cargo test --workspace
	cd packages/chotu-tts-web && bun test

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

build-web:
	cd packages/chotu-tts-web && bun install --frozen-lockfile || bun install
	cd packages/chotu-tts-web && bun run typecheck && bun run build

pack-lexicon:
	python3 scripts/pack_lexicon.py

fetch-weights:
	mkdir -p demo/models
	curl -fsSL https://huggingface.co/mlpupil/chotu-v03-bilingual-ckpt/resolve/main/wasm/chotu_v0_3_stream_i8.ctts \
		-o demo/models/chotu_v0_3_stream_i8.ctts
	curl -fsSL https://huggingface.co/mlpupil/chotu-v03-bilingual-ckpt/resolve/main/wasm/chotu_v0_3_stream_fp32.ctts \
		-o demo/models/chotu_v0_3_stream_fp32.ctts

demo: build-wasm fetch-weights
	@echo "Serving demo at http://127.0.0.1:8787"
	python3 -m http.server 8787 --directory demo

check: fmt clippy build-web test

publish-crate:
	cargo publish -p chotu-tts-core
