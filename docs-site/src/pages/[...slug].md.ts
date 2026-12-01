/**
 * Every docs page as Markdown, at its own path with .md in place of the trailing slash
 * (/guides/exact-ot/ → /guides/exact-ot.md): the title, then the page's source without MDX imports, comments and
 * components (a tab's code blocks stay, one after the other, each under its language in bold). The "Copy page"
 * button (PageTitle.astro) fetches it; machines can read it. The TDA docs build theirs the same way.
 */
import type { APIRoute, GetStaticPaths } from "astro";
import { getCollection, type CollectionEntry } from "astro:content";

export const getStaticPaths: GetStaticPaths = async () => {
  const docs = await getCollection("docs");
  return docs.map((entry) => ({
    params: { slug: entry.id === "index" ? "index" : entry.id },
    props: { entry },
  }));
};

export function markdownOf(entry: CollectionEntry<"docs">): string {
  const { title } = entry.data as { title: string };
  let fence: string | null = null;
  const body = (entry.body ?? "")
    .split("\n")
    // A code block's lines are kept as they are: its own `import` lines are code, not MDX.
    .filter((line) => {
      const open = /^\s*(`{3,}|~{3,})/.exec(line)?.[1];
      if (fence) {
        if (open && open[0] === fence[0] && open.length >= fence.length) fence = null;
        return true;
      }
      if (open) {
        fence = open;
        return true;
      }
      if (/^<TabItem label="\w+">\s*$/.test(line)) return true;
      return (
        !/^import .* from ["'][^"']+["'];?\s*$/.test(line) &&
        !/^\{\/\*.*\*\/\}\s*$/.test(line) &&
        !/^<!--.*-->$/.test(line) &&
        !/^<\/?[A-Z][\w.]*[^>]*>\s*$/.test(line) &&
        !/^<\/?div[^>]*>\s*$/.test(line) &&
        !/^<span id="[^"]*" \/>\s*$/.test(line)
      );
    })
    .map((line) =>
      line
        .replace(/^<TabItem label="(\w+)">\s*$/, "**$1**")
        .replace(/^<p class="api-packages">(.*)<\/p>$/, (_, text: string) =>
          text.replace(/<code>(.*?)<\/code>/g, "`$1`"),
        ),
    )
    .join("\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
  return `# ${title}\n\n${body}\n`;
}

export const GET: APIRoute = ({ props }) =>
  new Response(markdownOf((props as { entry: CollectionEntry<"docs"> }).entry), {
    headers: { "Content-Type": "text/markdown; charset=utf-8" },
  });
