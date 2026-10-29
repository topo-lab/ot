import { defineConfig } from "cypress";

// Smoke tests against `astro preview` (the built site at /ot/docs/; CYPRESS_BASE_URL overrides).
export default defineConfig({
  allowCypressEnv: false,
  e2e: {
    baseUrl: process.env.CYPRESS_BASE_URL ?? "http://localhost:58961/ot/docs",
    specPattern: "cypress/e2e/**/*.cy.ts",
    supportFile: false,
    video: false,
    viewportWidth: 1440,
    viewportHeight: 900,
    defaultCommandTimeout: 10000,
  },
});
