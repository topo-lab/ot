/**
 * TypeDoc plugin: no leading "|" in a table cell's union type. typedoc-plugin-markdown writes a union whose
 * markdown is longer than 70 characters (links count) one member a line, each line starting with "\|"; in a
 * table cell the line breaks go and the cell reads "| PointCloud | DistanceMatrix", a bar before the first
 * member. The cell keeps the members and the separators between them.
 */
import { MarkdownPageEvent } from "typedoc-plugin-markdown";

/** @param {string} markdown */
export function dropLeadingUnionBars(markdown) {
  return markdown
    .split("\n")
    .map((line) => (line.startsWith("|") ? line.replaceAll(" | \\| ", " | ") : line))
    .join("\n");
}

/** @param {import("typedoc").Application} app */
export function load(app) {
  app.renderer.on(MarkdownPageEvent.END, (page) => {
    if (page.contents) page.contents = dropLeadingUnionBars(page.contents);
  });
}
