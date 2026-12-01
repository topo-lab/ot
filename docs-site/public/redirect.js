// The pages that moved (src/integrations/redirects.mjs) load this script: it goes to the page named by its
// data-to attribute and keeps the fragment the reader came with, which a meta refresh drops.
(() => {
  const to = new URL(document.currentScript.dataset.to, location.href);
  if (!to.hash && location.hash) to.hash = location.hash;
  location.replace(to.href);
})();
