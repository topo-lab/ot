/**
 * The keys `using` looks a dispose method up under, and how to put a method
 * there (internal; the same rule as @topolab/tda-wasm's handles).
 *
 * Engines with explicit resource management call `obj[Symbol.dispose]()`.
 * Released Safari and Safari on iOS have no Symbol.dispose (MDN
 * compatibility data, 2026-10). Code that esbuild (and so Vite) or Babel
 * compiles from `using` falls back to `Symbol.for("Symbol.dispose")` there,
 * and an app may polyfill Symbol.dispose after this package has loaded;
 * compiled code reads whichever exists when the `using` block runs. A
 * disposable object therefore carries its method under the registry symbol
 * always, and under Symbol.dispose whenever one exists by the time the
 * object is created.
 */

/** The parts of the `Symbol` constructor read here. */
export type SymbolLike = { dispose?: symbol; for(key: string): symbol };

/** The registry symbol, then `symbols.dispose` when it is a different symbol. */
export function disposeKeys(symbols: SymbolLike): symbol[] {
  const registry = symbols.for("Symbol.dispose");
  const native = symbols.dispose;
  return typeof native === "symbol" && native !== registry ? [registry, native] : [registry];
}

/**
 * Define `method` (non-enumerable) on `proto` under each key of
 * `disposeKeys(Symbol)` it lacks. `Symbol` is read on every call, so calling
 * this as each object is created picks up a Symbol.dispose defined late.
 */
export function ensureDisposeKeys(proto: object, method: () => void): void {
  for (const key of disposeKeys(Symbol as unknown as SymbolLike)) {
    if (!Object.prototype.hasOwnProperty.call(proto, key)) {
      Object.defineProperty(proto, key, { value: method, configurable: true });
    }
  }
}
