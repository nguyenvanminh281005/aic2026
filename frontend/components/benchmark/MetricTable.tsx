import { ReactNode } from "react";
import Card from "@/components/ui/Card";
import { cn } from "@/lib/utils";

export interface Column<Row> {
  header: string;
  cell: (row: Row) => ReactNode;
  numeric?: boolean;
}

interface MetricTableProps<Row> {
  caption: string;
  columns: Column<Row>[];
  rows: Row[];
  rowKey: (row: Row) => string;
  highlight?: (row: Row) => boolean;
  note?: ReactNode;
}

export default function MetricTable<Row>({ caption, columns, rows, rowKey, highlight, note }: MetricTableProps<Row>) {
  return (
    <Card className="overflow-hidden">
      <div className="overflow-x-auto" tabIndex={0} role="region" aria-label={caption}>
        <table className="w-full text-sm">
          <caption className="px-4 pt-3 text-left text-sm font-semibold">{caption}</caption>
          <thead>
            <tr className="border-b border-line text-xs text-fg-muted">
              {columns.map((column) => (
                <th key={column.header} scope="col" className={cn("whitespace-nowrap px-4 py-2 font-medium", column.numeric ? "text-right" : "text-left")}>
                  {column.header}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-line">
            {rows.map((row) => (
              <tr key={rowKey(row)} className={cn(highlight?.(row) && "bg-primary-soft/60")}>
                {columns.map((column) => (
                  <td key={column.header} className={cn("px-4 py-2", column.numeric ? "text-right font-mono tabular-nums" : "text-left")}>
                    {column.cell(row)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {note && <p className="border-t border-line px-4 py-2 text-xs text-fg-muted">{note}</p>}
    </Card>
  );
}
