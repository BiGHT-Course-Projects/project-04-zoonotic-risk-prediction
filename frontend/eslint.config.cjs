const js = require("@eslint/js");
const globals = require("globals");

module.exports = [
  { ignores: ["node_modules/**", "test-results/**", "playwright-report/**"] },
  {
    files: ["**/*.js"],
    ignores: ["tests/**", "playwright.config.js"],
    languageOptions: { sourceType: "module", globals: globals.browser },
    rules: js.configs.recommended.rules,
  },
  {
    files: ["tests/**/*.js", "playwright.config.js", "eslint.config.cjs"],
    languageOptions: { sourceType: "commonjs", globals: { ...globals.node, ...globals.browser } },
    rules: js.configs.recommended.rules,
  },
];
