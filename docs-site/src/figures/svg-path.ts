/**
 * An SVG path helper for the plotted curves of the certificate, Sinkhorn, divergence and unbalanced figures
 * (kept beside plot.ts, which the template owns). No DOM.
 */

/** An SVG path through the points in order: "M x,y L x,y …", two decimals. */
export function polyline(pts: readonly { x: number; y: number }[]): string {
  return pts.map((p, t) => `${t ? "L" : "M"}${p.x.toFixed(2)},${p.y.toFixed(2)}`).join("");
}
