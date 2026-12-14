import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";
import { svelte } from "@sveltejs/vite-plugin-svelte";
import tailwindcss from "@tailwindcss/vite";

// `mvsplat-wasm` -> wasm-pack output (src/lib/wasm/pkg, built from ../brush-wasm)
// if present, otherwise the labelled mock trainer. Re-run vite after building pkg.
const pkgEntry = fileURLToPath(new URL("./src/lib/wasm/pkg/mvsplat_wasm.js", import.meta.url));
const mockEntry = fileURLToPath(new URL("./src/lib/wasm/mock.ts", import.meta.url));
const hasPkg = existsSync(pkgEntry);
if (!hasPkg) console.warn("[mvsplat] src/lib/wasm/pkg not found: browser engine uses the MOCK trainer (no real training).");

export default defineConfig({
  plugins: [tailwindcss(), svelte()],
  resolve: {
    alias: { "mvsplat-wasm": hasPkg ? pkgEntry : mockEntry },
  },
  define: {
    __MVSPLAT_MOCK__: JSON.stringify(!hasPkg),
  },
  worker: { format: "es" },
  server: {
    port: 5173,
    proxy: {
      "/api": { target: "http://127.0.0.1:8765", changeOrigin: true },
    },
  },
  preview: {
    proxy: {
      "/api": { target: "http://127.0.0.1:8765", changeOrigin: true },
    },
  },
  build: {
    outDir: "dist",
    target: "es2022",
    chunkSizeWarningLimit: 4096,
  },
});
