/**
 * The rendered width of an element in CSS pixels, kept current with a ResizeObserver, so a plot can use it as
 * its view-box width and draw its text at its true size at every screen width. `initial` is used before the
 * first measurement (and on the server).
 */
import { useEffect, useState, type RefObject } from "react";

export function usePlotWidth(ref: RefObject<HTMLElement | null>, initial: number, min = 280): number {
  const [width, setWidth] = useState(initial);
  useEffect(() => {
    const el = ref.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver((entries) => {
      const w = Math.round(entries[0]!.contentRect.width);
      if (w > 0) setWidth(Math.max(min, w));
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [ref, min]);
  return width;
}
