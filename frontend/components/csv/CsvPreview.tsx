import { Check, Copy, Download } from "lucide-react";
import Button from "@/components/ui/Button";
import Card from "@/components/ui/Card";
import { useClipboard } from "@/hooks/useClipboard";
import { toCsvText } from "@/lib/csv";
import { downloadTextFile } from "@/lib/utils";
import { CSVPreviewData, QueryType } from "@/types/csv";

interface CsvPreviewProps {
  queryType: QueryType;
  preview: CSVPreviewData;
  filename: string;
  canExport: boolean;
}

export default function CsvPreview({ queryType, preview, filename, canExport }: CsvPreviewProps) {
  const { copied, copy } = useClipboard();

  return (
    <Card className="p-4">
      <div className="mb-3 flex items-center justify-between gap-2">
        <h2 className="text-sm font-semibold">
          Xem trước <span className="font-normal text-fg-muted">({preview.rows.length} dòng)</span>
        </h2>
        <Button variant="secondary" size="sm" disabled={!canExport} onClick={() => copy(toCsvText(queryType, preview))}>
          {copied ? <Check className="size-4" aria-hidden="true" /> : <Copy className="size-4" aria-hidden="true" />}
          <span aria-live="polite">{copied ? "Đã chép" : "Chép"}</span>
        </Button>
      </div>

      <div className="max-h-64 overflow-auto rounded-lg border border-line" tabIndex={0} role="region" aria-label="Bảng CSV">
        <table className="w-full text-left text-xs">
          <thead className="sticky top-0 bg-surface-2">
            <tr>
              {preview.headers.map((header) => (
                <th key={header} scope="col" className="whitespace-nowrap px-3 py-2 font-semibold">
                  {header}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-line font-mono">
            {preview.rows.map((row, rowIndex) => (
              <tr key={rowIndex}>
                {row.map((cell, cellIndex) => (
                  <td key={cellIndex} className="whitespace-nowrap px-3 py-1.5">
                    {cell || "—"}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <Button className="mt-3 w-full" disabled={!canExport} onClick={() => downloadTextFile(filename, toCsvText(queryType, preview))}>
        <Download className="size-4" aria-hidden="true" />
        <span className="truncate">Tải {filename}</span>
      </Button>
      {!canExport && <p className="mt-2 text-center text-xs text-fg-muted">Nhập Video ID để xuất file.</p>}
    </Card>
  );
}
