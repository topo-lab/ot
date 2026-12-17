// Two equally weighted sites, optionally repeated. Shifting the target adds
// a row term and a column term to the costs, so the optimal plan is unchanged.
// The off-diagonal fraction is 1/(1+exp(gap²/reg)) by the 2x2 cross ratio.
export async function gpuAfterRejection(gpu, n) {
  const gap = 0.5, reg = 0.25, tol = 1e-5;
  const cloud = shift => ({ d: 1, coords: Float64Array.from({ length: n }, (_, i) => shift + gap * (i % 2)) });
  const a = new Float64Array(n).fill(1 / n);
  const solve = (shift, epsilon = reg) =>
    gpu.solve({ x: cloud(0), y: cloud(shift), a, b: a }, { reg: epsilon, tol, maxIter: 500 });
  const measure = (r, shift) => {
    const rows = new Float64Array(n), cols = new Float64Array(n);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      const c = (gap * (i % 2 - j % 2) - shift) ** 2;
      const entry = Math.exp((r.f[i] + r.g[j] - c) / reg) / (n * n);
      rows[i] += entry;
      cols[j] += entry;
    }
    const residual = v => v.reduce((s, x) => s + Math.abs(x - 1 / n), 0);
    const expected = shift ** 2 + gap ** 2 / (1 + Math.exp(gap ** 2 / reg));
    return { cost: r.transportCost, expected, converged: r.converged, row: residual(rows), column: residual(cols) };
  };

  const device = gpu.device;
  const create = device.createBuffer;
  const destroyed = new Map();
  device.createBuffer = function (descriptor) {
    const b = create.call(this, descriptor);
    const destroy = b.destroy;
    destroyed.set(b, 0);
    b.destroy = function () {
      destroyed.set(b, destroyed.get(b) + 1);
      destroy.call(this);
    };
    return b;
  };
  try {
    const first = await solve(0);
    const count = destroyed.size;
    const rejected = await solve(0, 0).then(() => false, e => e instanceof RangeError && /reg/.test(e.message));
    const noAllocation = destroyed.size === count;
    const [b, a2] = await Promise.all([solve(0.25), solve(0)]);
    const runs = [measure(first, 0), measure(b, 0.25), measure(a2, 0)];
    const released = [...destroyed.values()].filter(x => x === 1).length;
    const ok = rejected && noAllocation && count > 0 && released === destroyed.size &&
      runs.every(r => r.converged && Math.abs(r.cost - r.expected) < 2e-5 && r.row < 2e-5 && r.column < 2e-5);
    return { n, runs, allocated: destroyed.size, released, rejected, ok };
  } finally {
    delete device.createBuffer;
  }
}
