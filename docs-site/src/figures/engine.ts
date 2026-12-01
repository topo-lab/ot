/**
 * The package, loaded once per page for every figure: the first figure that computes imports `@topolab/ot`
 * and calls `load()`; the others reuse the same promise. The wasm binary resolves through the package's
 * own `new URL(…, import.meta.url)`.
 */
export type OtModule = typeof import("@topolab/ot");

let loading: Promise<OtModule> | null = null;

export function loadOt(): Promise<OtModule> {
  loading ??= import("@topolab/ot").then(async (ot) => {
    await ot.load();
    return ot;
  });
  // A failed load is not kept, so a later click can retry.
  loading.catch(() => {
    loading = null;
  });
  return loading;
}

/** Whether this browser exposes WebGPU (`navigator.gpu`); an adapter may still be missing. */
export function hasWebGpu(): boolean {
  return typeof navigator !== "undefined" && Boolean((navigator as Navigator & { gpu?: unknown }).gpu);
}
