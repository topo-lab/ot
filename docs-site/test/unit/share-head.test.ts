import assert from "node:assert/strict";
import { test } from "node:test";
import { applyShareHead, SHARE, shareTitle, type HeadEntry } from "../../src/lib/share-head.ts";

const meta = (head: HeadEntry[], key: string) =>
  head.filter((e) => e.tag === "meta" && (e.attrs?.property === key || e.attrs?.name === key));

test("the overview shares as the documentation, other pages under the site name", () => {
  assert.equal(shareTitle("", "Overview"), SHARE.overview);
  assert.equal(shareTitle("index", "Overview"), SHARE.overview);
  assert.equal(shareTitle("guides/sinkhorn", "Sinkhorn"), "Sinkhorn | topolab OT");
});

test("og:title is replaced, not duplicated, and the image tags are added once", () => {
  const head: HeadEntry[] = [
    { tag: "title", content: "Overview | topolab OT" },
    { tag: "meta", attrs: { property: "og:title", content: "Overview" } },
    { tag: "meta", attrs: { name: "twitter:card", content: "summary_large_image" } },
  ];
  applyShareHead(head, "", "Overview");
  for (const key of ["og:title", "og:image", "og:image:alt", "twitter:card", "twitter:image", "twitter:title"]) {
    assert.equal(meta(head, key).length, 1, key);
  }
  assert.equal(meta(head, "og:title")[0].attrs?.content, SHARE.overview);
  assert.equal(meta(head, "og:image")[0].attrs?.content, SHARE.image);
  assert.match(SHARE.image, /^https:\/\//);
});
