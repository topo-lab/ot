/**
 * Unit tests of live-setting.ts: liveMode, setLiveMode, onLiveMode, whenVisible,
 * figuresCollapsed and setFiguresCollapsed.
 * Run by `npm run test:unit`.
 */
import { afterEach, beforeEach, describe, test } from "node:test";
import assert from "node:assert/strict";
import {
  figuresCollapsed,
  liveMode,
  onLiveMode,
  setFiguresCollapsed,
  setLiveMode,
  whenVisible,
  type LiveMode,
} from "../../src/scripts/live-setting.ts";

class MemoryStorage implements Storage {
  private map = new Map<string, string>();
  throwOnGet = false;
  throwOnSet = false;

  get length(): number {
    return this.map.size;
  }
  clear(): void {
    this.map.clear();
  }
  getItem(key: string): string | null {
    if (this.throwOnGet) throw new Error("storage blocked");
    return this.map.get(key) ?? null;
  }
  key(index: number): string | null {
    return Array.from(this.map.keys())[index] ?? null;
  }
  removeItem(key: string): void {
    this.map.delete(key);
  }
  setItem(key: string, value: string): void {
    if (this.throwOnSet) throw new Error("storage blocked");
    this.map.set(key, String(value));
  }
}

interface FakeIntersectionEntry {
  isIntersecting: boolean;
}

type FakeObserverCallback = (entries: FakeIntersectionEntry[]) => void;

class FakeIntersectionObserver {
  static instances: FakeIntersectionObserver[] = [];
  readonly observed: Element[] = [];
  disconnected = false;
  readonly callback: FakeObserverCallback;
  readonly options: IntersectionObserverInit | undefined;

  constructor(callback: FakeObserverCallback, options?: IntersectionObserverInit) {
    this.callback = callback;
    this.options = options;
    FakeIntersectionObserver.instances.push(this);
  }
  observe(el: Element): void {
    this.observed.push(el);
  }
  disconnect(): void {
    this.disconnected = true;
  }
  trigger(isIntersecting: boolean): void {
    this.callback([{ isIntersecting }]);
  }
}

class FakeWindow extends EventTarget {
  requestIdleCallback?: (cb: () => void) => number;
}

const g = globalThis as Record<string, unknown>;
const originalDescriptors = new Map<string, PropertyDescriptor | undefined>();
const PATCHED_KEYS = ["localStorage", "window", "navigator", "IntersectionObserver"] as const;

let storage: MemoryStorage;
let fakeWindow: FakeWindow;

function setGlobal(key: string, value: unknown): void {
  Object.defineProperty(globalThis, key, {
    value,
    configurable: true,
    writable: true,
  });
}

beforeEach(() => {
  for (const key of PATCHED_KEYS) {
    originalDescriptors.set(key, Object.getOwnPropertyDescriptor(globalThis, key));
  }
  storage = new MemoryStorage();
  fakeWindow = new FakeWindow();
  FakeIntersectionObserver.instances = [];
  setGlobal("localStorage", storage);
  setGlobal("window", fakeWindow);
  setGlobal("navigator", {});
  setGlobal("IntersectionObserver", FakeIntersectionObserver);
});

afterEach(() => {
  for (const key of PATCHED_KEYS) {
    const desc = originalDescriptors.get(key);
    if (desc) Object.defineProperty(globalThis, key, desc);
    else delete g[key];
  }
  originalDescriptors.clear();
});

describe("liveMode and setLiveMode", () => {
  test("defaults to auto when unset and saveData is absent or false", () => {
    assert.equal(liveMode(), "auto");
    setGlobal("navigator", { connection: { saveData: false } });
    assert.equal(liveMode(), "auto");
  });

  test("defaults to manual when navigator.connection.saveData is true", () => {
    setGlobal("navigator", { connection: { saveData: true } });
    assert.equal(liveMode(), "manual");
  });

  test("persists auto and manual in localStorage and overrides saveData", () => {
    setGlobal("navigator", { connection: { saveData: true } });
    setLiveMode("auto");
    assert.equal(storage.getItem("topolab-docs:live-examples"), "auto");
    assert.equal(liveMode(), "auto");

    setLiveMode("manual");
    assert.equal(storage.getItem("topolab-docs:live-examples"), "manual");
    assert.equal(liveMode(), "manual");
  });

  test("ignores unrecognized values in localStorage and falls back to default", () => {
    storage.setItem("topolab-docs:live-examples", "invalid");
    assert.equal(liveMode(), "auto");
    setGlobal("navigator", { connection: { saveData: true } });
    assert.equal(liveMode(), "manual");
  });

  test("survives blocked localStorage on both read and write", () => {
    storage.throwOnGet = true;
    assert.equal(liveMode(), "auto");
    setGlobal("navigator", { connection: { saveData: true } });
    assert.equal(liveMode(), "manual");

    storage.throwOnSet = true;
    const seen: LiveMode[] = [];
    const off = onLiveMode((mode) => seen.push(mode));
    assert.doesNotThrow(() => setLiveMode("auto"));
    assert.deepEqual(seen, ["auto"]);
    off();
  });
});

describe("onLiveMode", () => {
  test("notifies subscribers on setLiveMode and stops after unsubscribe", () => {
    const seen: LiveMode[] = [];
    const off = onLiveMode((mode) => seen.push(mode));
    setLiveMode("manual");
    setLiveMode("auto");
    off();
    setLiveMode("manual");
    assert.deepEqual(seen, ["manual", "auto"]);
  });

  test("notifies subscribers on cross-tab storage events for the setting key only", () => {
    const seen: LiveMode[] = [];
    const off = onLiveMode((mode) => seen.push(mode));

    storage.setItem("topolab-docs:live-examples", "manual");
    const relevant = new Event("storage") as Event & { key: string | null };
    relevant.key = "topolab-docs:live-examples";
    fakeWindow.dispatchEvent(relevant);

    const unrelated = new Event("storage") as Event & { key: string | null };
    unrelated.key = "other-key";
    fakeWindow.dispatchEvent(unrelated);

    const cleared = new Event("storage") as Event & { key: string | null };
    cleared.key = null;
    fakeWindow.dispatchEvent(cleared);

    off();
    fakeWindow.dispatchEvent(relevant);
    assert.deepEqual(seen, ["manual"]);
  });
});

describe("whenVisible", () => {
  const fakeEl = {} as Element;

  test("observes the element with 200px vertical rootMargin and fires once via requestIdleCallback", () => {
    const idleQueue: (() => void)[] = [];
    fakeWindow.requestIdleCallback = (cb) => {
      idleQueue.push(cb);
      return idleQueue.length;
    };

    let calls = 0;
    whenVisible(fakeEl, () => {
      calls++;
    });

    assert.equal(FakeIntersectionObserver.instances.length, 1);
    const io = FakeIntersectionObserver.instances[0]!;
    assert.deepEqual(io.options, { rootMargin: "200px 0px" });
    assert.deepEqual(io.observed, [fakeEl]);
    assert.equal(io.disconnected, false);

    io.trigger(false);
    assert.equal(calls, 0);
    assert.equal(io.disconnected, false);

    io.trigger(true);
    assert.equal(io.disconnected, true);
    assert.equal(idleQueue.length, 1);
    assert.equal(calls, 0);

    // Triggering again after intersection must not schedule a second call.
    io.trigger(true);
    assert.equal(idleQueue.length, 1);

    idleQueue[0]!();
    assert.equal(calls, 1);
  });

  test("falls back to setTimeout when requestIdleCallback is absent", async () => {
    let calls = 0;
    const done = new Promise<void>((resolve) => {
      whenVisible(fakeEl, () => {
        calls++;
        resolve();
      });
    });
    const io = FakeIntersectionObserver.instances[0]!;
    io.trigger(true);
    assert.equal(io.disconnected, true);
    await done;
    assert.equal(calls, 1);
  });

  test("cancel disconnects the observer and prevents subsequent triggers from firing", () => {
    const idleQueue: (() => void)[] = [];
    fakeWindow.requestIdleCallback = (cb) => {
      idleQueue.push(cb);
      return idleQueue.length;
    };

    let calls = 0;
    const cancel = whenVisible(fakeEl, () => {
      calls++;
    });
    const io = FakeIntersectionObserver.instances[0]!;
    cancel();
    assert.equal(io.disconnected, true);
    io.trigger(true);
    assert.equal(idleQueue.length, 0);
    assert.equal(calls, 0);
  });
});

describe("figuresCollapsed and setFiguresCollapsed", () => {
  test("defaults to false and round-trips true/false via '1'/'0'", () => {
    assert.equal(figuresCollapsed(), false);
    setFiguresCollapsed(true);
    assert.equal(storage.getItem("topolab-docs:live-figures-collapsed"), "1");
    assert.equal(figuresCollapsed(), true);

    setFiguresCollapsed(false);
    assert.equal(storage.getItem("topolab-docs:live-figures-collapsed"), "0");
    assert.equal(figuresCollapsed(), false);
  });

  test("treats values other than '1' as false", () => {
    storage.setItem("topolab-docs:live-figures-collapsed", "true");
    assert.equal(figuresCollapsed(), false);
    storage.setItem("topolab-docs:live-figures-collapsed", "");
    assert.equal(figuresCollapsed(), false);
  });

  test("survives blocked localStorage", () => {
    storage.throwOnGet = true;
    assert.equal(figuresCollapsed(), false);
    storage.throwOnSet = true;
    assert.doesNotThrow(() => setFiguresCollapsed(true));
  });
});
