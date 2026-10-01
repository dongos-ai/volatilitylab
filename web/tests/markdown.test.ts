import { test } from "node:test";
import assert from "node:assert/strict";
import { inlineText, parseInline, parseMarkdown, safeHref } from "../src/lib/markdownParse.ts";

test("inline emphasis, code and escapes", () => {
  const nodes = parseInline("**Gradient boosting.** Uses `loss=\"gamma\"` on *h* sessions \\* not italic");
  assert.equal(nodes[0]?.type, "strong");
  assert.ok(nodes.some((n) => n.type === "code" && n.value === 'loss="gamma"'));
  assert.ok(nodes.some((n) => n.type === "em"));
  assert.match(inlineText(nodes), /\* not italic$/);
});

test("underscores inside words are not emphasis", () => {
  const nodes = parseInline("regressed on ln(rv_5), ln(rv_20) and ln(ewma_vol)");
  assert.equal(nodes.length, 1);
  assert.equal(inlineText(nodes), "regressed on ln(rv_5), ln(rv_20) and ln(ewma_vol)");
});

test("links are restricted to safe targets", () => {
  assert.equal(safeHref("https://example.org/a"), "https://example.org/a");
  assert.equal(safeHref("docs/methodology.md"), "docs/methodology.md");
  assert.equal(safeHref("#glossary"), "#glossary");
  assert.equal(safeHref("javascript:alert(1)"), null);
  assert.equal(safeHref("JaVaScRiPt:alert(1)"), null);
  assert.equal(safeHref("data:text/html,x"), null);
  assert.equal(safeHref("//evil.example"), null);
  const unsafe = parseInline("[click](javascript:alert(1))");
  assert.ok(unsafe.every((n) => n.type !== "link"));
  const safe = parseInline("[docs](https://example.org)");
  assert.equal(safe[0]?.type, "link");
  assert.equal(safe[0]?.type === "link" && safe[0].external, true);
});

test("raw HTML stays text", () => {
  const blocks = parseMarkdown("<img src=x onerror=alert(1)> text");
  assert.equal(blocks[0]?.type, "paragraph");
  assert.equal(blocks[0]?.type === "paragraph" && inlineText(blocks[0].children), "<img src=x onerror=alert(1)> text");
});

test("paragraphs, lists and nesting", () => {
  const src = "First line\ncontinues here.\n\n- one\n- two with **bold**\n  - nested\n- three\n\n1. a\n2. b\n\nAfter.";
  const blocks = parseMarkdown(src);
  assert.deepEqual(blocks.map((b) => b.type), ["paragraph", "list", "list", "paragraph"]);
  const bullets = blocks[1];
  assert.ok(bullets && bullets.type === "list" && !bullets.ordered && bullets.items.length === 3 && bullets.tight);
  const second = bullets.type === "list" ? bullets.items[1] : undefined;
  assert.deepEqual(second?.map((b) => b.type), ["paragraph", "list"]);
  const numbered = blocks[2];
  assert.ok(numbered && numbered.type === "list" && numbered.ordered && numbered.start === 1);
});

test("tables with alignment", () => {
  const src = "| Metric | Value |\n| :--- | ---: |\n| QLIKE | 0.123 |\n| a \\| b | 2 |";
  const [table] = parseMarkdown(src);
  assert.ok(table && table.type === "table");
  if (table.type !== "table") return;
  assert.deepEqual(table.align, ["left", "right"]);
  assert.equal(table.rows.length, 2);
  assert.equal(inlineText(table.rows[1]?.[0] ?? []), "a | b");
});

test("fenced code and headings", () => {
  const blocks = parseMarkdown("## Title\n\n```\nsigma = sqrt(x)\n```\n");
  assert.deepEqual(blocks.map((b) => b.type), ["heading", "code"]);
  assert.equal(blocks[1]?.type === "code" && blocks[1].value, "sigma = sqrt(x)");
});

test("empty input", () => {
  assert.deepEqual(parseMarkdown(""), []);
  assert.deepEqual(parseMarkdown(null), []);
});
