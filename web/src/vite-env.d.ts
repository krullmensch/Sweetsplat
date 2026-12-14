/// <reference types="svelte" />
/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_ENGINE?: "browser" | "server" | "auto";
}

/** true when the WASM alias resolved to the mock trainer (no pkg built). */
declare const __MVSPLAT_MOCK__: boolean;
