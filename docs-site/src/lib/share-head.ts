/**
 * What a link to a docs page shows when it is shared (X, Slack, Bluesky): Starlight's og:title is the bare page title,
 * so the overview shared as "Overview", and it names no image, so the card had none. Every page shares as
 * "<page> | topolab OT" (the overview as "topolab OT documentation"), with the product page's social image.
 */
export type HeadEntry = { tag: string; attrs?: Record<string, string | boolean | undefined>; content?: string };

export const SHARE = {
  site: "topolab OT",
  overview: "topolab OT documentation",
  image: "https://topolab.ai/ot/og-image.png",
  imageAlt: "topolab OT: optimal transport in the browser",
  imageWidth: "1200",
  imageHeight: "630",
} as const;

const isMeta = (entry: HeadEntry, key: string): boolean =>
  entry.tag === "meta" && (entry.attrs?.property === key || entry.attrs?.name === key);

/** The share title for a page: `id` is Starlight's entry id ("" or "index" for the overview). */
export function shareTitle(id: string, title: string): string {
  return id === "" || id === "index" ? SHARE.overview : `${title} | ${SHARE.site}`;
}

/** Sets og:title and adds the image tags, in place (Starlight renders the list after this runs). */
export function applyShareHead(head: HeadEntry[], id: string, title: string): HeadEntry[] {
  const set = (key: "property" | "name", name: string, content: string) => {
    const found = head.find((entry) => isMeta(entry, name));
    if (found) found.attrs = { ...found.attrs, content };
    else head.push({ tag: "meta", attrs: { [key]: name, content } });
  };
  set("property", "og:title", shareTitle(id, title));
  set("property", "og:image", SHARE.image);
  set("property", "og:image:width", SHARE.imageWidth);
  set("property", "og:image:height", SHARE.imageHeight);
  set("property", "og:image:alt", SHARE.imageAlt);
  set("name", "twitter:card", "summary_large_image");
  set("name", "twitter:image", SHARE.image);
  set("name", "twitter:title", shareTitle(id, title));
  return head;
}
