/**
 * Pages link to each other with root-relative docs paths ("/guides/exact-ot/", "/licences/",
 * "/getting-started/?lang=python#install"): the path below the docs root, with a trailing slash, then a query
 * and a fragment if any. The site mounts the docs under its base, so this plugin rewrites those links:
 *
 *   prefix         what to put in front of the path ("/ot/docs/" for Starlight under /ot/docs/, "/" at a root)
 *   trailingSlash  keep the trailing slash (Starlight's URLs) or drop it (a router's paths)
 *
 * External links ("https://…"), protocol-relative links ("//…"), in-page anchors ("#…"), relative links and
 * links that already start with the prefix are left alone.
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
      const beforeHash = hashAt === -1 ? url : url.slice(0, hashAt);
      const queryAt = beforeHash.indexOf("?");
      let path = queryAt === -1 ? beforeHash : beforeHash.slice(0, queryAt);
      const rest = (queryAt === -1 ? "" : beforeHash.slice(queryAt)) + (hashAt === -1 ? "" : url.slice(hashAt));
      path = path.replace(/^\/+/, "");
      if (!trailingSlash) path = path.replace(/\/+$/, "");
      else if (path && !path.endsWith("/")) path = `${path}/`;
      const joined = path ? `${base}${path}` : trailingSlash ? base : base.replace(/\/$/, "") || "/";
      node.url = `${joined}${rest}`;
    });
  };
}
