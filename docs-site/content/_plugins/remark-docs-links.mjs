/**
 * Shared by both renderers. Pages link to each other with root-relative docs paths ("/guides/exact-ot/",
 * "/references/#licences"): the path below the docs root, with a trailing slash. Each renderer mounts the
 * docs somewhere else, so this plugin rewrites those links:
 *
 *   prefix         what to put in front of the path ("/ot/docs/" for Starlight under /ot/docs/, "/" at a root)
 *   trailingSlash  keep the trailing slash (Starlight's URLs) or drop it (ot-site's router paths)
 *
 * External links ("https://…"), protocol-relative links ("//…"), in-page anchors ("#…"), relative links and
 * links that already start with the prefix (generated pages, such as starlight-typedoc's) are left alone.
 */
import { visit } from "unist-util-visit";

export default function remarkDocsLinks({ prefix = "/", trailingSlash = true } = {}) {
  const base = prefix.endsWith("/") ? prefix : `${prefix}/`;
  return (tree) => {
    visit(tree, ["link", "definition"], (node) => {
      const url = node.url;
      if (typeof url !== "string" || !url.startsWith("/") || url.startsWith("//")) return;
      if (base !== "/" && url.startsWith(base)) return;
      const hashAt = url.indexOf("#");
      let path = hashAt === -1 ? url : url.slice(0, hashAt);
      const hash = hashAt === -1 ? "" : url.slice(hashAt);
      path = path.replace(/^\/+/, "");
      if (!trailingSlash) path = path.replace(/\/+$/, "");
      else if (path && !path.endsWith("/")) path = `${path}/`;
      const joined = path ? `${base}${path}` : trailingSlash ? base : base.replace(/\/$/, "") || "/";
      node.url = `${joined}${hash}`;
    });
  };
}
