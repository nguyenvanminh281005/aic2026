import Button from "@/components/ui/Button";
import Card from "@/components/ui/Card";
import { Input } from "@/components/ui/Field";
import SegmentedControl from "@/components/ui/SegmentedControl";
import type { useFrameCursor } from "@/hooks/useFrameCursor";
import { QUERY_TYPES } from "@/lib/csv";
import { CSVConfig } from "@/types/csv";

const MAX_TRAKE_COLUMNS = 10;

interface CsvConfigFormProps {
  config: CSVConfig;
  fps?: number;
  videoError: string | null;
  cursor: ReturnType<typeof useFrameCursor>;
  onChange: (patch: Partial<CSVConfig>) => void;
}

export default function CsvConfigForm({ config, fps, videoError, cursor, onChange }: CsvConfigFormProps) {
  const resizeTrake = (value: string) => {
    const columns = Math.min(Math.max(parseInt(value, 10) || 1, 1), MAX_TRAKE_COLUMNS);
    const step = parseInt(config.increment, 10) || 30;
    onChange({ trakeFrames: Array.from({ length: columns }, (_, i) => config.trakeFrames[i] ?? String(i * step)) });
  };

  return (
    <Card className="space-y-3 p-4">
      <SegmentedControl label="Loại truy vấn" value={config.queryType} options={QUERY_TYPES} onChange={(queryType) => onChange({ queryType })} />

      <Input
        label="Video ID"
        value={config.videoName}
        onChange={(event) => onChange({ videoName: event.target.value.trim().toUpperCase() })}
        placeholder="L21_V001"
        className="font-mono"
        error={videoError}
      />

      <div className="grid grid-cols-2 gap-3">
        <Input label="Frame đích" type="number" min={0} value={config.frameIdx} onChange={(event) => cursor.setFrame(event.target.value)} />
        <Input label="Thời điểm" value={config.timestamp} onChange={(event) => cursor.setTimestamp(event.target.value)} placeholder="00:00:00" />
      </div>

      {config.queryType === "qa" && (
        <Input label="Câu trả lời" value={config.answer} onChange={(event) => onChange({ answer: event.target.value })} />
      )}

      {config.queryType === "trake" && (
        <div className="space-y-3 rounded-lg bg-surface-2 p-3">
          <Input label="Số cột TRAKE" type="number" min={1} max={MAX_TRAKE_COLUMNS} value={config.trakeFrames.length} onChange={(event) => resizeTrake(event.target.value)} />
          <div className="grid grid-cols-3 gap-2">
            {config.trakeFrames.map((value, index) => (
              <Input
                key={index}
                label={`Frame ${index + 1}`}
                type="number"
                min={0}
                value={value}
                onChange={(event) => onChange({ trakeFrames: config.trakeFrames.map((f, i) => (i === index ? event.target.value : f)) })}
              />
            ))}
          </div>
        </div>
      )}

      <div className="grid grid-cols-2 gap-3">
        <Input label="Bước frame" type="number" min={1} value={config.increment} onChange={(event) => onChange({ increment: event.target.value })} />
        <Input label="Số dòng" type="number" min={1} max={1000} value={config.numRows} onChange={(event) => onChange({ numRows: event.target.value })} />
      </div>
      {fps && (
        <Button variant="ghost" size="sm" onClick={() => onChange({ increment: String(Math.round(fps)) })}>
          Đặt bước frame = FPS ({Math.round(fps)})
        </Button>
      )}
    </Card>
  );
}
