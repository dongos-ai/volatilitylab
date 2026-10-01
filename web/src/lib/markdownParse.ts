/**
 * A small, safe Markdown parser for the subset the backend emits (src/reporting, model
 * descriptions, research notes):
 *
 *   paragraphs, # headings, **bold**, *italic* / _italic_, `inline code`, ``` fenced code,
 *   - bullet and 1. numbered lists (nested by indentation), [links](url), > quotes,
 *   GitHub-style tables with alignment rows, and --- rules.
 *
 * It produces a plain AST that src/lib/markdown.tsx renders with React elements. Raw HTML is never
 * interpreted (it stays text) and link targets are restricted to http(s), mailto and relative URLs.
 * Pure TypeScript with no DOM access, so it runs under `node --test`.
 */

export type Inline =
  | { type: "text"; value: string }
  | { type: "strong"; children: Inline[] }
  | { type: "em"; children: Inline[] }
  | { type: "code"; value: string }
  | { type: "link"; href: string; external: boolean; children: Inline[] }
  | { type: "br" };

export type Align = "left" | "right" | "center" | null;

export type Block =
  | { type: "paragraph"; children: Inline[] }
  | { type: "heading"; level: 1 | 2 | 3 | 4 | 5 | 6; children: Inline[] }
  | { type: "list"; ordered: boolean; start: number; tight: boolean; items: Block[][] }
  | { type: "table"; align: Align[]; header: Inline[][]; rows: Inline[][][] }
  | { type: "code"; value: string }
  | { type: "quote"; children: Block[] }
  | { type: "hr" };

// ---------------------------------------------------------------------------------------
// Links
// ---------------------------------------------------------------------------------------
const SCHEME = /^([a-z][a-z0-9+.-]*):/i;

/** The href if it is safe to render (http, https, mailto, or relative), else null. */
export function safeHref(raw: string): string | null {
  const href = raw.trim().replace(/^<|>$/g, "");
  if (href === "" || /[\u0000-\u001f\s]/.test(href)) return null;
  const m = SCHEME.exec(href);
  if (m && m[1] !== undefined) {
    const scheme = m[1].toLowerCase();
    return scheme === "http" || scheme === "https" || scheme === "mailto" ? href : null;
  }
  if (href.startsWith("//")) return null; // protocol-relative URLs leave the origin
  return href;
}

export function isExternalHref(href: string): boolean {
  return /^(https?:)?\/\//i.test(href) || /^mailto:/i.test(href);
}

// ---------------------------------------------------------------------------------------
// Inline
// ---------------------------------------------------------------------------------------
const ESCAPABLE = "\\`*_{}[]()#+-.!|<>~";
const isWordChar = (ch: string | undefined): boolean => ch !== undefined && /[\p{L}\p{N}]/u.test(ch);
const isSpace = (ch: string | undefined): boolean => ch === undefined || /\s/.test(ch);

function pushText(out: Inline[], value: string): void {
  if (value === "") return;
  const last = out[out.length - 1];
  if (last && last.type === "text") last.value += value;
  else out.push({ type: "text", value });
}

/** Index of the closing delimiter `delim` for an emphasis run opened at `from`, or -1. */
function findClosing(src: string, delim: string, from: number): number {
  let i = from;
  while (i < src.length) {
    const ch = src[i];
    if (ch === "\\") {
      i += 2;
      continue;
    }
    if (ch === "`") {
      const run = /^`+/.exec(src.slice(i))?.[0] ?? "`";
      const end = src.indexOf(run, i + run.length);
      i = end === -1 ? i + run.length : end + run.length;
      continue;
    }
    if (src.startsWith(delim, i)) {
      const before = src[i - 1];
      const after = src[i + delim.length];
      const closes = !isSpace(before) && (delim[0] !== "_" || !isWordChar(after));
      // "**" must not match the first half of a longer "***" run meant for nesting.
      if (closes && i > from) return i;
    }
    i += 1;
  }
  return -1;
}

function findBracketEnd(src: string, from: number): number {
  let depth = 0;
  for (let i = from; i < src.length; i += 1) {
    const ch = src[i];
    if (ch === "\\") {
      i += 1;
      continue;
    }
    if (ch === "[") depth += 1;
    else if (ch === "]") {
      depth -= 1;
      if (depth === 0) return i;
    }
  }
  return -1;
}

export function parseInline(src: string): Inline[] {
  const out: Inline[] = [];
  let i = 0;
  while (i < src.length) {
    const ch = src[i] as string;

    if (ch === "\\" && i + 1 < src.length && ESCAPABLE.includes(src[i + 1] as string)) {
      pushText(out, src[i + 1] as string);
      i += 2;
      continue;
    }

    if (ch === "`") {
      const run = /^`+/.exec(src.slice(i))?.[0] ?? "`";
      const end = src.indexOf(run, i + run.length);
      if (end !== -1) {
        let code = src.slice(i + run.length, end);
        if (code.length > 2 && code.startsWith(" ") && code.endsWith(" ")) code = code.slice(1, -1);
        out.push({ type: "code", value: code });
        i = end + run.length;
        continue;
      }
      pushText(out, run);
      i += run.length;
      continue;
    }

    if (ch === "[") {
      const close = findBracketEnd(src, i);
      if (close !== -1 && src[close + 1] === "(") {
        const paren = src.indexOf(")", close + 2);
        if (paren !== -1) {
          const target = src.slice(close + 2, paren).trim().split(/\s+/)[0] ?? "";
          const label = parseInline(src.slice(i + 1, close));
          const href = safeHref(target);
          if (href !== null) out.push({ type: "link", href, external: isExternalHref(href), children: label });
          else out.push(...label); // unsafe target: keep the words, drop the link
          i = paren + 1;
          continue;
        }
      }
    }

    if (ch === "*" || ch === "_") {
      const double = src[i + 1] === ch;
      const delim = double ? ch + ch : ch;
      const before = src[i - 1];
      const after = src[i + delim.length];
      const opens = !isSpace(after) && (ch !== "_" || !isWordChar(before));
      if (opens) {
        const close = findClosing(src, delim, i + delim.length);
        if (close !== -1) {
          const children = parseInline(src.slice(i + delim.length, close));
          out.push(double ? { type: "strong", children } : { type: "em", children });
          i = close + delim.length;
          continue;
        }
      }
      pushText(out, delim);
      i += delim.length;
      continue;
    }

    if (ch === "\n") {
      // Two trailing spaces before a newline = hard break; otherwise a soft break (space).
      const text = out[out.length - 1];
      if (text && text.type === "text" && / {2,}$/.test(text.value)) {
        text.value = text.value.replace(/ +$/, "");
        out.push({ type: "br" });
      } else {
        pushText(out, " ");
      }
      i += 1;
      continue;
    }

    pushText(out, ch);
    i += 1;
  }
  return out;
}

// ---------------------------------------------------------------------------------------
// Blocks
// ---------------------------------------------------------------------------------------
const LIST_ITEM = /^( *)([-*+]|\d{1,9}[.)])[ \t]+(.*)$/;
const HEADING = /^ {0,3}(#{1,6})[ \t]+(.*?)[ \t#]*$/;
const FENCE = /^ {0,3}(```+|~~~+)(.*)$/;
const HR = /^ {0,3}([-*_])( *\1){2,} *$/;
const TABLE_DELIM = /^ *\|? *:?-+:? *(\| *:?-+:? *)*\|? *$/;
const QUOTE = /^ {0,3}> ?(.*)$/;

const isBlank = (line: string | undefined): boolean => line === undefined || line.trim() === "";
const indentOf = (line: string): number => (/^ */.exec(line)?.[0].length ?? 0);

function splitRow(line: string): string[] {
  let s = line.trim();
  if (s.startsWith("|")) s = s.slice(1);
  if (s.endsWith("|") && !s.endsWith("\\|")) s = s.slice(0, -1);
  const cells: string[] = [];
  let cur = "";
  for (let i = 0; i < s.length; i += 1) {
    const ch = s[i] as string;
    if (ch === "\\" && s[i + 1] === "|") {
      cur += "\\|";
      i += 1;
    } else if (ch === "|") {
      cells.push(cur.trim());
      cur = "";
    } else {
      cur += ch;
    }
  }
  cells.push(cur.trim());
  return cells;
}

function parseAlign(cell: string): Align {
  const c = cell.trim();
  const left = c.startsWith(":");
  const right = c.endsWith(":");
  if (left && right) return "center";
  if (right) return "right";
  if (left) return "left";
  return null;
}

function startsBlock(lines: string[], i: number): boolean {
  const line = lines[i] ?? "";
  return (
    HEADING.test(line) ||
    FENCE.test(line) ||
    HR.test(line) ||
    QUOTE.test(line) ||
    LIST_ITEM.test(line) ||
    (line.includes("|") && TABLE_DELIM.test(lines[i + 1] ?? "") && (lines[i + 1] ?? "").includes("-"))
  );
}

function parseList(lines: string[], start: number): [Block, number] {
  const first = LIST_ITEM.exec(lines[start] ?? "");
  if (!first) throw new Error("parseList called on a non-list line");
  const baseIndent = (first[1] ?? "").length;
  const ordered = /\d/.test(first[2] ?? "");
  const startNumber = ordered ? Number.parseInt(first[2] ?? "1", 10) : 1;
  const items: string[][] = [];
  let contentIndent = baseIndent + (first[2] ?? "").length + 1;
  let current: string[] = [];
  let loose = false;
  let i = start;

  while (i < lines.length) {
    const line = lines[i] as string;
    if (isBlank(line)) {
      // A blank line continues the list only if the next non-blank line belongs to it.
      let j = i + 1;
      while (j < lines.length && isBlank(lines[j])) j += 1;
      const next = lines[j];
      if (next === undefined) break;
      const m = LIST_ITEM.exec(next);
      const sameList = m !== null && (m[1] ?? "").length === baseIndent && /\d/.test(m[2] ?? "") === ordered;
      if (sameList || indentOf(next) >= contentIndent) {
        current.push("");
        loose = true;
        i += 1;
        continue;
      }
      break;
    }
    const m = LIST_ITEM.exec(line);
    if (m !== null) {
      const indent = (m[1] ?? "").length;
      if (indent === baseIndent) {
        if (/\d/.test(m[2] ?? "") !== ordered) break;
        if (i !== start) items.push(current);
        current = [m[3] ?? ""];
        contentIndent = baseIndent + (m[2] ?? "").length + 1;
        i += 1;
        continue;
      }
      if (indent < baseIndent) break;
      current.push(line.slice(Math.min(indent, contentIndent)));
      i += 1;
      continue;
    }
    const indent = indentOf(line);
    if (indent >= Math.min(contentIndent, baseIndent + 2)) {
      current.push(line.slice(Math.min(indent, contentIndent)));
      i += 1;
      continue;
    }
    // Lazy continuation of the item's paragraph (only right after a non-blank line).
    if (!isBlank(lines[i - 1]) && !startsBlock(lines, i)) {
      current.push(line.trim());
      i += 1;
      continue;
    }
    break;
  }
  items.push(current);
  const parsed = items.map((itemLines) => parseBlockLines(itemLines));
  const tight = !loose && parsed.every((blocks) => blocks.filter((b) => b.type === "paragraph").length <= 1);
  return [{ type: "list", ordered, start: startNumber, tight, items: parsed }, i];
}

function parseBlockLines(lines: string[]): Block[] {
  const blocks: Block[] = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i] as string;
    if (isBlank(line)) {
      i += 1;
      continue;
    }

    const fence = FENCE.exec(line);
    if (fence) {
      const marker = (fence[1] ?? "```").slice(0, 3);
      const body: string[] = [];
      i += 1;
      while (i < lines.length && !(lines[i] as string).trim().startsWith(marker)) {
        body.push(lines[i] as string);
        i += 1;
      }
      i += 1; // closing fence (or end of input)
      blocks.push({ type: "code", value: body.join("\n") });
      continue;
    }

    const heading = HEADING.exec(line);
    if (heading) {
      const level = Math.min((heading[1] ?? "#").length, 6) as 1 | 2 | 3 | 4 | 5 | 6;
      blocks.push({ type: "heading", level, children: parseInline(heading[2] ?? "") });
      i += 1;
      continue;
    }

    if (line.includes("|") && TABLE_DELIM.test(lines[i + 1] ?? "") && (lines[i + 1] ?? "").includes("-")) {
      const header = splitRow(line);
      const align = splitRow(lines[i + 1] as string).map(parseAlign);
      const rows: Inline[][][] = [];
      i += 2;
      while (i < lines.length && !isBlank(lines[i]) && (lines[i] as string).includes("|")) {
        const cells = splitRow(lines[i] as string);
        const row: Inline[][] = [];
        for (let c = 0; c < header.length; c += 1) row.push(parseInline(cells[c] ?? ""));
        rows.push(row);
        i += 1;
      }
      while (align.length < header.length) align.push(null);
      blocks.push({ type: "table", align: align.slice(0, header.length), header: header.map(parseInline), rows });
      continue;
    }

    if (HR.test(line)) {
      blocks.push({ type: "hr" });
      i += 1;
      continue;
    }

    if (QUOTE.test(line)) {
      const body: string[] = [];
      while (i < lines.length && !isBlank(lines[i])) {
        const q = QUOTE.exec(lines[i] as string);
        body.push(q ? (q[1] ?? "") : (lines[i] as string));
        i += 1;
      }
      blocks.push({ type: "quote", children: parseBlockLines(body) });
      continue;
    }

    if (LIST_ITEM.test(line)) {
      const [list, next] = parseList(lines, i);
      blocks.push(list);
      i = next;
      continue;
    }

    const para: string[] = [line.replace(/^\s+/, "")];
    i += 1;
    while (i < lines.length && !isBlank(lines[i]) && !startsBlock(lines, i)) {
      para.push((lines[i] as string).replace(/^\s+/, ""));
      i += 1;
    }
    // Keep trailing double spaces (hard breaks) on all but the last line.
    blocks.push({ type: "paragraph", children: parseInline(para.join("\n").replace(/\s+$/, "")) });
  }
  return blocks;
}

/** Parse Markdown source into blocks. Tabs count as 4 spaces; CRLF is normalised. */
export function parseMarkdown(source: string | null | undefined): Block[] {
  if (source === null || source === undefined || source.trim() === "") return [];
  const lines = source.replace(/\r\n?/g, "\n").replace(/\t/g, "    ").split("\n");
  return parseBlockLines(lines);
}

/** Plain text of inline nodes (for aria-labels and tests). */
export function inlineText(nodes: Inline[]): string {
  return nodes
    .map((n) => {
      switch (n.type) {
        case "text":
        case "code":
          return n.value;
        case "br":
          return "\n";
        case "strong":
        case "em":
        case "link":
          return inlineText(n.children);
      }
    })
    .join("");
}
