import type { ExportFile } from "../api/types";
import { Icon } from "./Icon";

const TYPE_LABELS: Record<string, string> = {
  "text/csv": "CSV",
  "application/json": "JSON",
  "text/markdown": "Markdown",
  "application/zip": "ZIP",
  "text/plain": "Text",
  "application/vnd.apache.parquet": "Parquet",
};

export function mediaTypeLabel(mediaType: string): string {
  const base = mediaType.split(";")[0]?.trim().toLowerCase() ?? "";
  return TYPE_LABELS[base] ?? (base.split("/")[1]?.toUpperCase() || "File");
}

export interface ExportLinkProps {
  file: ExportFile;
  /** One line on what the file contains (default: the server's file.description, if any). */
  description?: string;
  className?: string;
}

/**
 * A download link for a run export. The filename is the server's (synthetic runs are prefixed
 * SYNTHETIC_DEMO_DATA_), so a downloaded file always says where its numbers came from.
 */
export function ExportLink({ file, description, className }: ExportLinkProps) {
  const text = description ?? file.description ?? null;
  return (
    <a className={["export-link", className].filter(Boolean).join(" ")} href={file.url} download={file.filename}>
      <Icon name="download" className="export-link__icon" />
      <span className="export-link__text">
        <span className="export-link__label">{file.label}</span>
        <span className="export-link__file">
          {file.filename}
          <span className="export-link__type">{mediaTypeLabel(file.media_type)}</span>
        </span>
        {text ? <span className="export-link__desc">{text}</span> : null}
      </span>
    </a>
  );
}
