/**
 * Safe Markdown renderer: parses with ./markdownParse.ts and builds React elements. No HTML
 * string is ever injected (no dangerouslySetInnerHTML); raw HTML in the source stays text.
 */
import { Fragment, type ReactNode } from "react";
import { NoWrapDates } from "../components/NoWrapDates";
import { parseMarkdown, type Block, type Inline } from "./markdownParse";

function renderInline(nodes: Inline[], keyPrefix = "i"): ReactNode[] {
  return nodes.map((node, index) => {
    const key = `${keyPrefix}-${index}`;
    switch (node.type) {
      case "text":
        // ISO dates stay on one line ("2024-09-16", never "2024-" / "09-16").
        return (
          <Fragment key={key}>
            <NoWrapDates text={node.value} />
          </Fragment>
        );
      case "strong":
        return <strong key={key}>{renderInline(node.children, key)}</strong>;
      case "em":
        return <em key={key}>{renderInline(node.children, key)}</em>;
      case "code":
        return (
          <code key={key} className="md-code">
            {node.value}
          </code>
        );
      case "br":
        return <br key={key} />;
      case "link":
        return node.external ? (
          <a key={key} href={node.href} target="_blank" rel="noopener noreferrer">
            {renderInline(node.children, key)}
            <span className="visually-hidden"> (opens in a new tab)</span>
          </a>
        ) : (
          <a key={key} href={node.href} rel="noopener">
            {renderInline(node.children, key)}
          </a>
        );
    }
  });
}

type HeadingTag = "h2" | "h3" | "h4" | "h5" | "h6";

function renderBlocks(blocks: Block[], headingOffset: number, keyPrefix = "b"): ReactNode[] {
  return blocks.map((block, index) => {
    const key = `${keyPrefix}-${index}`;
    switch (block.type) {
      case "paragraph":
        return <p key={key}>{renderInline(block.children, key)}</p>;
      case "heading": {
        const level = Math.min(6, Math.max(2, block.level + headingOffset));
        const Tag = `h${level}` as HeadingTag;
        return (
          <Tag key={key} className="md-heading">
            {renderInline(block.children, key)}
          </Tag>
        );
      }
      case "list": {
        const items = block.items.map((item, i) => {
          const itemKey = `${key}-${i}`;
          if (block.tight) {
            // Tight lists render their single paragraph inline (no <p> margins).
            return (
              <li key={itemKey}>
                {item.map((child, c) =>
                  child.type === "paragraph" ? (
                    <Fragment key={`${itemKey}-${c}`}>{renderInline(child.children, `${itemKey}-${c}`)}</Fragment>
                  ) : (
                    renderBlocks([child], headingOffset, `${itemKey}-${c}`)
                  ),
                )}
              </li>
            );
          }
          return <li key={itemKey}>{renderBlocks(item, headingOffset, itemKey)}</li>;
        });
        return block.ordered ? (
          <ol key={key} start={block.start !== 1 ? block.start : undefined}>
            {items}
          </ol>
        ) : (
          <ul key={key}>{items}</ul>
        );
      }
      case "table":
        return (
          <div key={key} className="md-table-wrap">
            <table className="md-table">
              <thead>
                <tr>
                  {block.header.map((cell, c) => (
                    <th key={c} scope="col" style={block.align[c] ? { textAlign: block.align[c] ?? undefined } : undefined}>
                      {renderInline(cell, `${key}-h${c}`)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {block.rows.map((row, r) => (
                  <tr key={r}>
                    {row.map((cell, c) => (
                      <td key={c} style={block.align[c] ? { textAlign: block.align[c] ?? undefined } : undefined}>
                        {renderInline(cell, `${key}-${r}-${c}`)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        );
      case "code":
        return (
          <pre key={key} className="md-pre">
            <code>{block.value}</code>
          </pre>
        );
      case "quote":
        return <blockquote key={key}>{renderBlocks(block.children, headingOffset, key)}</blockquote>;
      case "hr":
        return <hr key={key} />;
    }
  });
}

export interface MarkdownProps {
  /** Markdown source from the backend (null/empty renders nothing). */
  source: string | null | undefined;
  /**
   * Render a single paragraph's inline content without a <p> wrapper (for help texts, table
   * notes and other short strings). Multi-block sources still render as blocks.
   */
  inline?: boolean;
  /** Added to Markdown heading levels ("#" -> h2 by default, since views own the h1/h2). */
  headingOffset?: number;
  className?: string;
}

export function Markdown({ source, inline = false, headingOffset = 1, className }: MarkdownProps) {
  const blocks = parseMarkdown(source);
  if (blocks.length === 0) return null;
  const first = blocks[0];
  if (inline && blocks.length === 1 && first && first.type === "paragraph") {
    return <span className={className}>{renderInline(first.children)}</span>;
  }
  return <div className={className ? `md ${className}` : "md"}>{renderBlocks(blocks, headingOffset)}</div>;
}
