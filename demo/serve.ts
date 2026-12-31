#!/usr/bin/env bun
import { resolve, extname } from "node:path";

const DEMO_DIR = resolve(import.meta.dir);
const PORT = Number(process.env.PORT ?? 8787);
const HOST = process.env.HOST ?? "127.0.0.1";

const MIME: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".wasm": "application/wasm",
  ".wav": "audio/wav",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".tzf": "application/octet-stream",
  ".gz": "application/octet-stream",
  ".ctts": "application/octet-stream",
  ".clex": "application/octet-stream",
};

const server = Bun.serve({
  hostname: HOST,
  port: PORT,
  async fetch(req) {
    const url = new URL(req.url);
    const rel = decodeURIComponent(url.pathname === "/" ? "/index.html" : url.pathname);
    const full = resolve(DEMO_DIR, `.${rel}`);
    if (!full.startsWith(DEMO_DIR)) {
      return new Response("Forbidden", { status: 403 });
    }
    const file = Bun.file(full);
    if (!(await file.exists())) {
      return new Response("Not Found", { status: 404 });
    }
    const ext = extname(full).toLowerCase();
    const headers: Record<string, string> = {
      "Content-Type": MIME[ext] ?? "application/octet-stream",
    };
    if (rel.startsWith("/models/") || rel.startsWith("/vendor/")) {
      headers["Cache-Control"] = "public, max-age=31536000, immutable";
    } else if (rel.startsWith("/data/")) {
      headers["Cache-Control"] = "public, max-age=86400";
    } else {
      headers["Cache-Control"] = "no-cache";
    }
    return new Response(file, { headers });
  },
});

console.log(`Serving demo at http://${server.hostname}:${server.port}`);
console.log(`  Chotu-TTS: http://${server.hostname}:${server.port}/`);
console.log(`  TinyASR:   http://${server.hostname}:${server.port}/tinyasr.html`);
