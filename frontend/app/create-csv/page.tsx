"use client";

import { useState, useEffect, useRef, Suspense } from "react";
import { useSearchParams } from "next/navigation";
import Card from "@/components/ui/Card";
import TextInput from "@/components/ui/TextInput";
import Button from "@/components/ui/Button";
import LoadingSpinner from "@/components/ui/LoadingSpinner";
import VideoPlayer from "@/components/search/VideoPlayer";
import { getVideoMetadata, VideoMetadata } from "@/lib/api/video";
import { timestampToSeconds, formatTimestamp } from "@/lib/utils";
import { QueryType, CSVConfig, CSVPreviewData } from "@/types/csv";
import { 
  Download, 
  Upload, 
  ArrowLeft, 
  Film, 
  FileText, 
  Check, 
  Copy, 
  Sliders, 
  Table, 
  X,
  Play,
  RotateCcw,
  Loader2
} from "lucide-react";
import Link from "next/link";

// Type for saved file configuration
interface SavedFileConfig {
  name: string;
  content: string;
  queryType: QueryType;
  videoName: string;
  frameIdx: string;
  timestamp: string;
  answer: string;
  increment: string;
  numRows: string;
  trakeColumns: string;
  trakeFrames: string[];
}

function CreateCSVContent() {
  const searchParams = useSearchParams();
  const initialVideoId = searchParams.get("video_id") || "";
  const initialFrameIdx = searchParams.get("frame_idx") || "";
  const initialTimestamp = searchParams.get("timestamp") || "";

  // Form states
  const [queryType, setQueryType] = useState<QueryType>("kis");
  const [videoName, setVideoName] = useState(initialVideoId);
  const [frameIdx, setFrameIdx] = useState(initialFrameIdx);
  const [timestamp, setTimestamp] = useState(initialTimestamp);
  const [answer, setAnswer] = useState("");
  const [increment, setIncrement] = useState("30");
  const [numRows, setNumRows] = useState("10");
  const [trakeColumns, setTrakeColumns] = useState("3");
  const [trakeFrames, setTrakeFrames] = useState<string[]>(["0", "30", "60"]); // TRAKE frame values
  
  // Query file management
  const [queryFiles, setQueryFiles] = useState<{name: string, content: string}[]>([]);
  const [activeFileIndex, setActiveFileIndex] = useState<number>(0);
  const [queryText, setQueryText] = useState("");
  
  // Store all file configs (key: filename, value: config)
  const [fileConfigs, setFileConfigs] = useState<Map<string, Omit<SavedFileConfig, 'name' | 'content'>>>(new Map());

  // Video metadata
  const [videoMetadata, setVideoMetadata] = useState<VideoMetadata | null>(null);
  const [isLoadingVideo, setIsLoadingVideo] = useState(false);
  const [videoError, setVideoError] = useState<string | null>(null);

  // CSV Preview
  const [csvPreview, setCsvPreview] = useState<CSVPreviewData>({ headers: [], rows: [] });

  // Track seek time to pass to video player
  const [seekToTime, setSeekToTime] = useState<number | undefined>(undefined);
  const lastUserInputRef = useRef<'frame' | 'timestamp' | 'video' | null>(null);
  const hasInitialSeekRef = useRef(false); // Track if we've done initial seek from URL params
  const isSwitchingFileRef = useRef(false); // Track if we're currently switching files

  // Load saved files from localStorage on mount
  useEffect(() => {
    try {
      const savedData = localStorage.getItem('csv-query-files');
      if (savedData) {
        const parsed: SavedFileConfig[] = JSON.parse(savedData);
        if (parsed.length > 0) {
          // Convert to simple format for queryFiles
          const files = parsed.map(f => ({ name: f.name, content: f.content }));
          setQueryFiles(files);
          
          // Build fileConfigs Map
          const configsMap = new Map<string, Omit<SavedFileConfig, 'name' | 'content'>>();
          parsed.forEach(f => {
            configsMap.set(f.name, {
              queryType: f.queryType,
              videoName: f.videoName,
              frameIdx: f.frameIdx,
              timestamp: f.timestamp,
              answer: f.answer,
              increment: f.increment,
              numRows: f.numRows,
              trakeColumns: f.trakeColumns,
              trakeFrames: f.trakeFrames,
            });
          });
          setFileConfigs(configsMap);
          
          // Restore first file's configuration
          const firstFile = parsed[0];
          setActiveFileIndex(0);
          setQueryText(firstFile.content);
          setQueryType(firstFile.queryType);
          setVideoName(firstFile.videoName || initialVideoId);
          setFrameIdx(firstFile.frameIdx || initialFrameIdx);
          setTimestamp(firstFile.timestamp || initialTimestamp);
          setAnswer(firstFile.answer || "");
          setIncrement(firstFile.increment || "30");
          setNumRows(firstFile.numRows || "10");
          setTrakeColumns(firstFile.trakeColumns || "3");
          setTrakeFrames(firstFile.trakeFrames || ["0", "30", "60"]);
          
          console.log(`💾 Restored ${files.length} saved file(s) from localStorage`);
        }
      }
    } catch (error) {
      console.error("Error loading saved files:", error);
    }
  }, []);

  // Load video metadata when video name has 8 characters
  useEffect(() => {
    const loadVideoMetadata = async () => {
      if (videoName.length >= 8) {
        try {
          setIsLoadingVideo(true);
          setVideoError(null);
          console.log("🎬 Loading video metadata for:", videoName);
          
          const metadata = await getVideoMetadata(videoName);
          setVideoMetadata(metadata);
          
          // Set default increment to FPS if not already set
          if (increment === "30" && metadata.fps) {
            setIncrement(Math.round(metadata.fps).toString());
          }
        } catch (error: any) {
          console.error("❌ Error loading video:", error);
          setVideoError(error.message || "Failed to load video");
          setVideoMetadata(null);
        } finally {
          setIsLoadingVideo(false);
        }
      } else {
        setVideoMetadata(null);
        setVideoError(null);
      }
    };

    loadVideoMetadata();
  }, [videoName]);

  // Initial seek when coming from search page with timestamp/frame_idx
  useEffect(() => {
    if (!videoMetadata?.fps || hasInitialSeekRef.current) return;
    
    // If we have initial timestamp or frame_idx from URL params, seek to that position
    if (initialTimestamp || initialFrameIdx) {
      hasInitialSeekRef.current = true;
      
      let seekSeconds = 0;
      if (initialTimestamp) {
        seekSeconds = timestampToSeconds(initialTimestamp);
      } else if (initialFrameIdx) {
        const frame = parseInt(initialFrameIdx);
        if (!isNaN(frame)) {
          seekSeconds = frameToSeconds(frame);
        }
      }
      
      console.log("🎯 Initial seek to:", seekSeconds, "seconds");
      setSeekToTime(seekSeconds);
    }
  }, [videoMetadata, initialTimestamp, initialFrameIdx]);

  // Convert frame index to timestamp (MM:SS format)
  const frameToTimestamp = (frame: number): string => {
    if (!videoMetadata?.fps) return "00:00";
    const totalSeconds = frame / videoMetadata.fps;
    const minutes = Math.floor(totalSeconds / 60);
    const seconds = Math.floor(totalSeconds % 60);
    return `${minutes.toString().padStart(2, '0')}:${seconds.toString().padStart(2, '0')}`;
  };

  // Convert frame index to seconds
  const frameToSeconds = (frame: number): number => {
    if (!videoMetadata?.fps) return 0;
    return frame / videoMetadata.fps;
  };

  // Convert timestamp to frame index
  const timestampToFrame = (ts: string): number => {
    if (!videoMetadata?.fps) return 0;
    const totalSeconds = timestampToSeconds(ts);
    return Math.floor(totalSeconds * videoMetadata.fps);
  };

  // Convert seconds to timestamp string (HH:MM:SS or MM:SS format)
  const secondsToTimestamp = (seconds: number): string => {
    return formatTimestamp(seconds);
  };

  // Convert seconds to frame index
  const secondsToFrame = (seconds: number): number => {
    if (!videoMetadata?.fps) return 0;
    return Math.floor(seconds * videoMetadata.fps);
  };

  // Detect query type from filename
  const detectQueryType = (filename: string): QueryType => {
    const lower = filename.toLowerCase();
    if (lower.includes('trake')) return 'trake';
    if (lower.includes('qa')) return 'qa';
    if (lower.includes('kis')) return 'kis';
    return 'kis'; // default
  };

  // Get filename without extension
  const getFilenameWithoutExt = (filename: string): string => {
    return filename.replace(/\.[^/.]+$/, "");
  };

  // Save current state to localStorage
  const saveToLocalStorage = () => {
    try {
      if (queryFiles.length === 0) return;
      
      // Update current file's config in the map
      const updatedConfigs = new Map(fileConfigs);
      const currentFile = queryFiles[activeFileIndex];
      if (currentFile) {
        const currentConfig = {
          queryType,
          videoName,
          frameIdx,
          timestamp,
          answer,
          increment,
          numRows,
          trakeColumns,
          trakeFrames,
        };
        updatedConfigs.set(currentFile.name, currentConfig);
        console.log(`💾 Auto-saving config for ${currentFile.name}, frameIdx: ${frameIdx}`);
      }
      
      // Convert to array for localStorage - preserve existing configs for other files
      const savedConfigs: SavedFileConfig[] = queryFiles.map(file => {
        // Use updated config if exists (including current file), otherwise use default
        const config = updatedConfigs.get(file.name);
        
        if (!config) {
          // No saved config for this file, use defaults
          return {
            name: file.name,
            content: file.content,
            queryType: detectQueryType(file.name),
            videoName: "",
            frameIdx: "0",
            timestamp: "00:00",
            answer: "",
            increment: "30",
            numRows: "10",
            trakeColumns: "3",
            trakeFrames: ["0", "30", "60"],
          };
        }
        
        // Use saved config
        return {
          name: file.name,
          content: file.content,
          ...config,
        };
      });
      
      localStorage.setItem('csv-query-files', JSON.stringify(savedConfigs));
      setFileConfigs(updatedConfigs);
      console.log(`💾 Saved ${savedConfigs.length} file(s) to localStorage`);
    } catch (error) {
      console.error("Error saving to localStorage:", error);
    }
  };

  // Handle video time update (when user seeks/plays video)
  const handleVideoTimeUpdate = (currentTime: number) => {
    // Chỉ update nếu thay đổi từ video player (không phải từ input)
    if (lastUserInputRef.current === 'frame' || lastUserInputRef.current === 'timestamp') {
      // Reset sau khi đã seek xong
      lastUserInputRef.current = null;
      return;
    }
    
    lastUserInputRef.current = 'video';
    const newTimestamp = secondsToTimestamp(currentTime);
    const newFrameIdx = secondsToFrame(currentTime);
    
    setTimestamp(newTimestamp);
    setFrameIdx(newFrameIdx.toString());
  };

  // Update timestamp when frame index changes (manual input)
  const handleFrameIdxChange = (value: string) => {
    lastUserInputRef.current = 'frame';
    setFrameIdx(value);
    
    if (videoMetadata?.fps && value) {
      const frame = parseInt(value);
      if (!isNaN(frame) && frame >= 0) {
        const newTimestamp = frameToTimestamp(frame);
        const newSeconds = frameToSeconds(frame);
        setTimestamp(newTimestamp);
        setSeekToTime(newSeconds); // Trigger video seek
      }
    }
  };

  // Update frame index when timestamp changes (manual input)
  const handleTimestampChange = (ts: string) => {
    lastUserInputRef.current = 'timestamp';
    setTimestamp(ts);
    
    if (videoMetadata?.fps) {
      const frame = timestampToFrame(ts);
      const seconds = timestampToSeconds(ts);
      setFrameIdx(frame.toString());
      setSeekToTime(seconds); // Trigger video seek
    }
  };

  // Handle TRAKE columns change
  const handleTrakeColumnsChange = (value: string) => {
    const numCols = parseInt(value) || 3;
    setTrakeColumns(value);
    
    // Initialize or resize trakeFrames array
    const newFrames = Array(numCols).fill(0).map((_, i) => {
      if (i < trakeFrames.length) {
        return trakeFrames[i];
      }
      // Auto-fill with increment pattern
      const inc = parseInt(increment) || 30;
      return (i * inc).toString();
    });
    setTrakeFrames(newFrames);
  };

  // Handle individual TRAKE frame change
  const handleTrakeFrameChange = (index: number, value: string) => {
    const newFrames = [...trakeFrames];
    newFrames[index] = value;
    setTrakeFrames(newFrames);
  };

  // Generate CSV preview
  useEffect(() => {
    generateCSVPreview();
  }, [queryType, videoName, frameIdx, answer, increment, numRows, trakeColumns, trakeFrames]);

  // Auto-save to localStorage when config changes
  useEffect(() => {
    // Skip auto-save if we're switching files or no files loaded
    if (isSwitchingFileRef.current || queryFiles.length === 0) {
      return;
    }
    
    saveToLocalStorage();
  }, [queryType, videoName, frameIdx, timestamp, answer, increment, numRows, trakeColumns, trakeFrames]);

  const generateCSVPreview = () => {
    const startFrame = parseInt(frameIdx) || 0;
    const inc = parseInt(increment) || 30;
    const rows = parseInt(numRows) || 10;
    const trakeCol = parseInt(trakeColumns) || 3;

    let headers: string[] = [];
    let previewRows: string[][] = [];

    if (queryType === "kis") {
      headers = ["Video ID", "Frame Index"];
      for (let i = 0; i < rows; i++) {
        const frame = startFrame + (i * inc);
        previewRows.push([videoName, frame.toString()]);
      }
    } else if (queryType === "qa") {
      headers = ["Video ID", "Frame Index", "Answer"];
      for (let i = 0; i < rows; i++) {
        const frame = startFrame + (i * inc);
        previewRows.push([videoName, frame.toString(), answer || ""]);
      }
    } else if (queryType === "trake") {
      headers = ["Video ID"];
      for (let i = 1; i <= trakeCol; i++) {
        headers.push(`Frame Index ${i}`);
      }
      for (let i = 0; i < rows; i++) {
        const row = [videoName];
        for (let j = 0; j < trakeCol; j++) {
          // Use trakeFrames base values + row increment
          const baseFrame = parseInt(trakeFrames[j] || "0");
          const frame = baseFrame + (i * inc);
          row.push(frame.toString());
        }
        previewRows.push(row);
      }
    }

    setCsvPreview({ headers, rows: previewRows });
  };

  // Export CSV
  const handleExportCSV = () => {
    if (!videoName) {
      alert("Please enter a video name");
      return;
    }

    let csvContent = "";
    
    // Add headers (no header for KIS and TRAKE)
    if (queryType === "qa") {
      // No headers for actual export, just data
    }

    // Add rows
    csvPreview.rows.forEach(row => {
      if (queryType === "qa") {
        // Format: VideoID, FrameIdx, "Answer"
        csvContent += `${row[0]}, ${row[1]}, "${row[2]}"\n`;
      } else {
        // Format: VideoID, FrameIdx (or multiple for TRAKE)
        csvContent += row.join(", ") + "\n";
      }
    });

    // Create blob and download
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const link = document.createElement("a");
    const url = URL.createObjectURL(blob);
    link.setAttribute("href", url);
    
    // Generate filename: use txt filename if available, otherwise use video name
    let filename = `${videoName}_${queryType}_query.csv`;
    if (queryFiles.length > 0 && activeFileIndex < queryFiles.length) {
      const activeFile = queryFiles[activeFileIndex];
      filename = getFilenameWithoutExt(activeFile.name) + '.csv';
    }
    
    link.setAttribute("download", filename);
    link.style.visibility = 'hidden';
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);

    console.log("✅ CSV exported:", filename);
  };

  // Upload query files (multiple) - merge with existing files
  const handleUploadQuery = (event: React.ChangeEvent<HTMLInputElement>) => {
    const files = event.target.files;
    if (!files || files.length === 0) {
      console.log("⚠️ No files selected");
      return;
    }

    console.log(`📁 Selected ${files.length} file(s)`);
    const newFiles: {name: string, content: string}[] = [];
    let filesProcessed = 0;

    Array.from(files).forEach((file, index) => {
      console.log(`📖 Reading file ${index + 1}: ${file.name}`);
      const reader = new FileReader();
      
      reader.onerror = (error) => {
        console.error(`❌ Error reading file ${file.name}:`, error);
        filesProcessed++;
      };
      
      reader.onload = (e) => {
        const content = e.target?.result as string;
        console.log(`✅ File ${file.name} loaded, length: ${content.length}`);
        
        // Check if file already exists
        const existingIndex = queryFiles.findIndex(f => f.name === file.name);
        if (existingIndex === -1) {
          newFiles.push({ name: file.name, content: content.trim() });
        } else {
          console.log(`⚠️ File ${file.name} already exists, skipping`);
        }
        
        filesProcessed++;

        // When all files are processed
        if (filesProcessed === files.length) {
          console.log(`🎉 Processed ${filesProcessed} files, ${newFiles.length} new`);
          
          // Merge new files with existing files
          const mergedFiles = [...queryFiles, ...newFiles];
          setQueryFiles(mergedFiles);
          
          // If this is the first upload, set active to first file
          if (queryFiles.length === 0 && newFiles.length > 0) {
            setActiveFileIndex(0);
            setQueryText(newFiles[0].content);
            const detectedType = detectQueryType(newFiles[0].name);
            setQueryType(detectedType);
            console.log(`📤 Active file: ${newFiles[0].name}, type: ${detectedType}`);
          }
          
          // Save to localStorage will be triggered by useEffect
        }
      };
      
      reader.readAsText(file);
    });

    // Reset input so same files can be uploaded again
    event.target.value = '';
  };

  // Switch active file
  const handleSwitchFile = (index: number) => {
    if (index < 0 || index >= queryFiles.length) return;
    if (index === activeFileIndex) return; // Already on this file
    
    console.log(`🔄 Switching from ${queryFiles[activeFileIndex]?.name} to ${queryFiles[index]?.name}`);
    
    // Set flag to prevent auto-save during switch
    isSwitchingFileRef.current = true;
    
    // Save current file's config before switching
    const updatedConfigs = new Map(fileConfigs);
    const currentFile = queryFiles[activeFileIndex];
    if (currentFile) {
      const currentConfig = {
        queryType,
        videoName,
        frameIdx,
        timestamp,
        answer,
        increment,
        numRows,
        trakeColumns,
        trakeFrames,
      };
      updatedConfigs.set(currentFile.name, currentConfig);
      console.log(`💾 Saved config for ${currentFile.name}:`, currentConfig);
    }
    
    // Switch to new file
    const newFile = queryFiles[index];
    
    // Load saved config for new file
    const savedConfig = updatedConfigs.get(newFile.name);
    if (savedConfig) {
      // Restore saved configuration
      console.log(`📖 Restoring config for ${newFile.name}:`, savedConfig);
      setQueryType(savedConfig.queryType);
      setVideoName(savedConfig.videoName);
      setFrameIdx(savedConfig.frameIdx);
      setTimestamp(savedConfig.timestamp);
      setAnswer(savedConfig.answer);
      setIncrement(savedConfig.increment);
      setNumRows(savedConfig.numRows);
      setTrakeColumns(savedConfig.trakeColumns);
      setTrakeFrames(savedConfig.trakeFrames);
    } else {
      // New file without saved config - use defaults
      const detectedType = detectQueryType(newFile.name);
      console.log(`✨ New file ${newFile.name}, using defaults`);
      setQueryType(detectedType);
      setVideoName("");
      setFrameIdx("0");
      setTimestamp("00:00");
      setAnswer("");
      setIncrement("30");
      setNumRows("10");
      setTrakeColumns("3");
      setTrakeFrames(["0", "30", "60"]);
    }
    
    setQueryText(newFile.content);
    setActiveFileIndex(index);
    setFileConfigs(updatedConfigs);
    
    // Reset flag after state updates complete
    setTimeout(() => {
      isSwitchingFileRef.current = false;
      console.log(`✅ Switch complete to ${newFile.name}`);
    }, 100);
  };

  // Delete a file
  const handleDeleteFile = (index: number) => {
    if (index < 0 || index >= queryFiles.length) return;
    
    const fileName = queryFiles[index].name;
    const newFiles = queryFiles.filter((_, i) => i !== index);
    
    // Remove from fileConfigs
    const updatedConfigs = new Map(fileConfigs);
    updatedConfigs.delete(fileName);
    setFileConfigs(updatedConfigs);
    
    // Update active index if needed
    let newActiveIndex = activeFileIndex;
    if (index === activeFileIndex) {
      // If deleting active file, switch to previous or first
      newActiveIndex = index > 0 ? index - 1 : 0;
    } else if (index < activeFileIndex) {
      // If deleting before active, shift active index
      newActiveIndex = activeFileIndex - 1;
    }
    
    setQueryFiles(newFiles);
    
    if (newFiles.length > 0) {
      setActiveFileIndex(newActiveIndex);
      const newActiveFile = newFiles[newActiveIndex];
      setQueryText(newActiveFile.content);
      
      // Load config for new active file
      const savedConfig = updatedConfigs.get(newActiveFile.name);
      if (savedConfig) {
        setQueryType(savedConfig.queryType);
        setVideoName(savedConfig.videoName);
        setFrameIdx(savedConfig.frameIdx);
        setTimestamp(savedConfig.timestamp);
        setAnswer(savedConfig.answer);
        setIncrement(savedConfig.increment);
        setNumRows(savedConfig.numRows);
        setTrakeColumns(savedConfig.trakeColumns);
        setTrakeFrames(savedConfig.trakeFrames);
      } else {
        const detectedType = detectQueryType(newActiveFile.name);
        setQueryType(detectedType);
      }
    } else {
      // No files left, clear everything
      setActiveFileIndex(0);
      setQueryText("");
      localStorage.removeItem('csv-query-files');
    }
    
    console.log(`🗑️ Deleted file: ${fileName}, ${newFiles.length} files remaining`);
  };

  // Frame and seconds step controls
  const handleStepFrame = (delta: number) => {
    const curFrame = parseInt(frameIdx) || 0;
    const newFrame = Math.max(0, curFrame + delta);
    handleFrameIdxChange(newFrame.toString());
  };

  const handleStepSeconds = (delta: number) => {
    const curSeconds = timestampToSeconds(timestamp);
    const newSeconds = Math.max(0, curSeconds + delta);
    handleTimestampChange(secondsToTimestamp(newSeconds));
  };

  // Copy CSV to clipboard
  const [isCopied, setIsCopied] = useState(false);
  const handleCopyCSV = () => {
    let csvText = "";
    csvPreview.rows.forEach(row => {
      if (queryType === "qa") {
        csvText += `${row[0]}, ${row[1]}, "${row[2]}"\n`;
      } else {
        csvText += row.join(", ") + "\n";
      }
    });
    navigator.clipboard.writeText(csvText);
    setIsCopied(true);
    setTimeout(() => setIsCopied(false), 2000);
  };

  return (
    <main className="h-full bg-slate-100/60 overflow-hidden flex flex-col">
      {/* Top Header Bar */}
      <header className="bg-white border-b border-gray-200 px-4 py-2.5 flex-shrink-0 shadow-xs">
        <div className="flex items-center justify-between gap-4">
          {/* Left: Brand & Back */}
          <div className="flex items-center gap-3">
            <Link
              href="/search"
              className="inline-flex items-center justify-center w-8 h-8 rounded-lg bg-gray-100 hover:bg-gray-200 text-gray-700 transition-colors"
              title="Quay lại tìm kiếm"
            >
              <ArrowLeft className="w-4 h-4" />
            </Link>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base sm:text-lg font-bold text-gray-900 leading-tight">
                  Create CSV Submission
                </h1>
                <span className={`text-[10px] sm:text-[11px] font-bold px-2 py-0.5 rounded-full uppercase tracking-wider ${
                  queryType === 'kis' ? 'bg-blue-100 text-blue-700' :
                  queryType === 'qa' ? 'bg-purple-100 text-purple-700' :
                  'bg-amber-100 text-amber-800'
                }`}>
                  {queryType} mode
                </span>
              </div>
              <p className="text-xs text-gray-500 hidden sm:block">
                Tạo và xuất file CSV nộp kết quả thi đấu AIC
              </p>
            </div>
          </div>

          {/* Right: Actions */}
          <div className="flex items-center gap-2">
            {/* Upload Button */}
            <label className="cursor-pointer inline-flex items-center gap-1.5 px-3 py-1.5 bg-slate-100 hover:bg-slate-200 text-slate-800 border border-slate-300 rounded-lg text-xs font-semibold transition-all shadow-xs">
              <Upload className="w-3.5 h-3.5 text-slate-600" />
              <span className="hidden sm:inline">Upload Query (.txt)</span>
              <span className="sm:hidden">Upload</span>
              {queryFiles.length > 0 && (
                <span className="bg-blue-600 text-white rounded-full px-1.5 py-0.2 text-[10px]">
                  {queryFiles.length}
                </span>
              )}
              <input
                type="file"
                accept=".txt"
                multiple
                onChange={handleUploadQuery}
                className="hidden"
              />
            </label>

            {/* Export Button */}
            <button
              onClick={handleExportCSV}
              disabled={!videoName}
              className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold transition-all shadow-xs ${
                videoName
                  ? 'bg-emerald-600 hover:bg-emerald-700 text-white cursor-pointer hover:shadow'
                  : 'bg-gray-200 text-gray-400 cursor-not-allowed'
              }`}
            >
              <Download className="w-3.5 h-3.5" />
              <span>Export CSV ({csvPreview.rows.length})</span>
            </button>
          </div>
        </div>
      </header>

      {/* Query Files & Prompt Bar (if loaded) */}
      {queryFiles.length > 0 && (
        <div className="bg-white border-b border-gray-200 px-4 py-2 flex-shrink-0">
          <div className="flex flex-col gap-1.5">
            {/* Tabs */}
            <div className="flex items-center gap-1.5 overflow-x-auto no-scrollbar pb-0.5">
              <span className="text-[11px] font-bold text-gray-400 uppercase tracking-wider mr-1 flex-shrink-0 flex items-center gap-1">
                <FileText className="w-3 h-3" /> Files:
              </span>
              {queryFiles.map((file, index) => (
                <div
                  key={index}
                  className={`group flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium transition-all flex-shrink-0 cursor-pointer ${
                    activeFileIndex === index
                      ? 'bg-blue-600 text-white shadow-xs'
                      : 'bg-slate-100 hover:bg-slate-200 text-slate-700 border border-slate-200/80'
                  }`}
                  onClick={() => handleSwitchFile(index)}
                >
                  <span className="max-w-[140px] truncate">{file.name}</span>
                  <button
                    onClick={(e) => {
                      e.stopPropagation();
                      handleDeleteFile(index);
                    }}
                    className={`rounded-full p-0.5 transition-colors ${
                      activeFileIndex === index
                        ? 'hover:bg-blue-700 text-white'
                        : 'hover:bg-red-100 hover:text-red-600 text-gray-400'
                    }`}
                    title="Xoá file"
                  >
                    <X className="w-3 h-3" />
                  </button>
                </div>
              ))}
            </div>

            {/* Active Query Text Preview */}
            {queryFiles[activeFileIndex] && (
              <div className="flex items-center justify-between gap-2 p-2 bg-slate-50 border border-slate-200 rounded-lg text-xs">
                <div className="flex-1 min-w-0 font-mono text-slate-800 line-clamp-2 select-all">
                  <span className="font-sans font-semibold text-slate-500 mr-2 uppercase text-[10px] bg-slate-200/80 px-1.5 py-0.5 rounded">
                    Query
                  </span>
                  {queryFiles[activeFileIndex].content}
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Main 2-Column Work Area */}
      <div className="flex-1 p-3 sm:p-4 min-h-0 overflow-hidden">
        <div className="h-full grid grid-cols-1 lg:grid-cols-12 gap-3.5 overflow-hidden">
          
          {/* Left Column: Configuration & CSV Table (5 of 12) */}
          <div className="lg:col-span-5 h-full flex flex-col gap-3 overflow-y-auto pr-0.5">
            
            {/* Card 1: Configuration Form */}
            <div className="bg-white rounded-xl border border-gray-200 p-3.5 shadow-xs flex-shrink-0">
              <div className="flex items-center justify-between mb-3 border-b border-gray-100 pb-2">
                <h2 className="text-xs font-bold uppercase tracking-wider text-gray-700 flex items-center gap-1.5">
                  <Sliders className="w-3.5 h-3.5 text-blue-600" />
                  Query Configuration
                </h2>
              </div>

              <div className="space-y-2.5">
                {/* Query Type Segmented Switch */}
                <div>
                  <label className="block text-xs font-semibold text-gray-600 mb-1">
                    Query Type
                  </label>
                  <div className="grid grid-cols-3 gap-1 bg-slate-100 p-1 rounded-lg border border-slate-200">
                    <button
                      type="button"
                      onClick={() => setQueryType("kis")}
                      className={`py-1 text-xs font-semibold rounded-md transition-all ${
                        queryType === "kis"
                          ? "bg-white text-blue-600 shadow-xs"
                          : "text-slate-600 hover:text-slate-900"
                      }`}
                    >
                      KIS
                    </button>
                    <button
                      type="button"
                      onClick={() => setQueryType("qa")}
                      className={`py-1 text-xs font-semibold rounded-md transition-all ${
                        queryType === "qa"
                          ? "bg-white text-purple-600 shadow-xs"
                          : "text-slate-600 hover:text-slate-900"
                      }`}
                    >
                      Q&A
                    </button>
                    <button
                      type="button"
                      onClick={() => setQueryType("trake")}
                      className={`py-1 text-xs font-semibold rounded-md transition-all ${
                        queryType === "trake"
                          ? "bg-white text-amber-700 shadow-xs"
                          : "text-slate-600 hover:text-slate-900"
                      }`}
                    >
                      TRAKE
                    </button>
                  </div>
                </div>

                {/* Video ID */}
                <div>
                  <div className="flex items-center justify-between mb-1">
                    <label className="text-xs font-semibold text-gray-600">
                      Video ID (8 ký tự)
                    </label>
                    {videoName.length >= 8 && (
                      <span className="text-[11px] font-medium text-emerald-600 flex items-center gap-1">
                        <Check className="w-3 h-3" /> Hợp lệ
                      </span>
                    )}
                  </div>
                  <TextInput
                    value={videoName}
                    onChange={(e) => setVideoName(e.target.value)}
                    placeholder="K01_V006 hoặc L01_V001"
                  />
                  {isLoadingVideo && (
                    <div className="text-xs text-blue-600 mt-1 flex items-center gap-1.5 font-medium">
                      <Loader2 className="w-3.5 h-3.5 animate-spin" /> Đang tải video...
                    </div>
                  )}
                  {videoError && (
                    <p className="text-xs text-red-600 mt-1">{videoError}</p>
                  )}
                </div>

                {/* Frame Index & Timestamp */}
                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <TextInput
                      label="Target Frame"
                      type="number"
                      value={frameIdx}
                      onChange={(e) => handleFrameIdxChange(e.target.value)}
                      placeholder="0"
                    />
                  </div>
                  <div>
                    <TextInput
                      label="Timestamp (MM:SS)"
                      value={timestamp}
                      onChange={(e) => handleTimestampChange(e.target.value)}
                      placeholder="00:00"
                    />
                  </div>
                </div>

                {/* Q&A Answer (QA only) */}
                {queryType === "qa" && (
                  <div className="p-2.5 bg-purple-50/70 border border-purple-100 rounded-lg">
                    <TextInput
                      label="Answer Text"
                      value={answer}
                      onChange={(e) => setAnswer(e.target.value)}
                      placeholder="Nhập câu trả lời..."
                    />
                  </div>
                )}

                {/* TRAKE Columns & Frames (TRAKE only) */}
                {queryType === "trake" && (
                  <div className="p-2.5 bg-amber-50/60 border border-amber-200/80 rounded-lg space-y-2">
                    <div className="flex items-center justify-between">
                      <label className="text-xs font-semibold text-amber-900">
                        TRAKE Columns:
                      </label>
                      <input
                        type="number"
                        min="1"
                        max="10"
                        value={trakeColumns}
                        onChange={(e) => handleTrakeColumnsChange(e.target.value)}
                        className="w-16 px-2 py-0.5 text-xs border border-amber-300 rounded bg-white text-center font-bold"
                      />
                    </div>
                    <div className="grid grid-cols-3 gap-1.5">
                      {trakeFrames.map((frameVal, idx) => (
                        <TextInput
                          key={idx}
                          label={`Frame ${idx + 1}`}
                          type="number"
                          value={frameVal}
                          onChange={(e) => handleTrakeFrameChange(idx, e.target.value)}
                          placeholder={`Col ${idx + 1}`}
                        />
                      ))}
                    </div>
                  </div>
                )}

                {/* Frame Increment & Number of Rows */}
                <div className="grid grid-cols-2 gap-2 pt-0.5">
                  <div>
                    <div className="flex items-center justify-between mb-1">
                      <label className="text-xs font-semibold text-gray-600">
                        Frame Step
                      </label>
                      {videoMetadata?.fps && (
                        <button
                          type="button"
                          onClick={() => setIncrement(Math.round(videoMetadata.fps).toString())}
                          className="text-[10px] text-blue-600 bg-blue-50 hover:bg-blue-100 px-1.5 py-0.5 rounded font-medium"
                          title="Đặt bước nhảy = FPS video"
                        >
                          = FPS ({Math.round(videoMetadata.fps)})
                        </button>
                      )}
                    </div>
                    <TextInput
                      type="number"
                      value={increment}
                      onChange={(e) => setIncrement(e.target.value)}
                      placeholder="30"
                    />
                  </div>
                  <div>
                    <label className="block text-xs font-semibold text-gray-600 mb-1">
                      Rows Count
                    </label>
                    <TextInput
                      type="number"
                      value={numRows}
                      onChange={(e) => setNumRows(e.target.value)}
                      placeholder="10"
                    />
                  </div>
                </div>
              </div>
            </div>

            {/* Card 2: CSV Preview */}
            <div className="bg-white rounded-xl border border-gray-200 p-3.5 shadow-xs flex-1 flex flex-col min-h-[220px]">
              <div className="flex items-center justify-between mb-2 pb-2 border-b border-gray-100 flex-shrink-0">
                <div className="flex items-center gap-1.5">
                  <Table className="w-3.5 h-3.5 text-emerald-600" />
                  <h3 className="text-xs font-bold uppercase tracking-wider text-gray-700">CSV Output Preview</h3>
                </div>
                <div className="flex items-center gap-2">
                  <span className="text-[11px] font-bold text-gray-500 bg-gray-100 px-2 py-0.5 rounded-full">
                    {csvPreview.rows.length} rows
                  </span>
                  <button
                    type="button"
                    onClick={handleCopyCSV}
                    className="text-xs text-gray-600 hover:text-blue-600 font-medium flex items-center gap-1 bg-gray-50 hover:bg-gray-100 px-2 py-0.5 rounded border border-gray-200 transition-colors"
                    title="Copy CSV to clipboard"
                  >
                    {isCopied ? (
                      <>
                        <Check className="w-3 h-3 text-green-600" />
                        <span className="text-green-600">Copied</span>
                      </>
                    ) : (
                      <>
                        <Copy className="w-3 h-3" />
                        <span>Copy</span>
                      </>
                    )}
                  </button>
                </div>
              </div>

              {/* Table */}
              <div className="flex-1 overflow-x-auto overflow-y-auto border border-gray-200 rounded-lg max-h-48 bg-slate-50/50">
                <table className="min-w-full divide-y divide-gray-200 text-xs">
                  <thead className="bg-slate-100 sticky top-0">
                    <tr>
                      {csvPreview.headers.map((hdr, idx) => (
                        <th
                          key={idx}
                          className="px-3 py-1.5 text-left text-[11px] font-bold text-slate-600 uppercase tracking-wider whitespace-nowrap"
                        >
                          {hdr}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="bg-white divide-y divide-gray-100">
                    {csvPreview.rows.map((row, rIdx) => (
                      <tr key={rIdx} className="hover:bg-blue-50/40 transition-colors">
                        {row.map((cell, cIdx) => (
                          <td
                            key={cIdx}
                            className="px-3 py-1.5 whitespace-nowrap text-slate-800 font-mono text-[11px]"
                          >
                            {queryType === "qa" && cIdx === 2 ? `"${cell}"` : cell}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {/* Bottom Export Button */}
              <div className="mt-2.5 pt-2 border-t border-gray-100 flex-shrink-0">
                <button
                  type="button"
                  onClick={handleExportCSV}
                  disabled={!videoName}
                  className={`w-full py-2 px-4 rounded-lg font-semibold text-xs flex items-center justify-center gap-2 transition-all ${
                    videoName
                      ? 'bg-emerald-600 hover:bg-emerald-700 text-white shadow-xs cursor-pointer'
                      : 'bg-gray-100 text-gray-400 cursor-not-allowed'
                  }`}
                >
                  <Download className="w-3.5 h-3.5" />
                  Export CSV ({queryFiles.length > 0 && activeFileIndex < queryFiles.length ? getFilenameWithoutExt(queryFiles[activeFileIndex].name) + '.csv' : `${videoName || 'result'}_${queryType}.csv`})
                </button>
              </div>
            </div>

          </div>

          {/* Right Column: Video Inspector (7 of 12) */}
          <div className="lg:col-span-7 h-full flex flex-col overflow-y-auto">
            {videoName.length >= 8 ? (
              <div className="bg-white rounded-xl border border-gray-200 p-3.5 shadow-xs flex flex-col h-full">
                
                {/* Header */}
                <div className="flex items-center justify-between mb-2.5 border-b border-gray-100 pb-2 flex-shrink-0">
                  <div className="flex items-center gap-2">
                    <Film className="w-4 h-4 text-blue-600" />
                    <h2 className="text-xs font-bold uppercase tracking-wider text-gray-700">Video Inspector:</h2>
                    <span className="font-mono text-xs font-bold text-blue-600 bg-blue-50 px-2 py-0.5 rounded border border-blue-100">
                      {videoName}
                    </span>
                  </div>

                  {videoMetadata && (
                    <div className="flex items-center gap-1.5 text-xs text-gray-500 font-mono">
                      <span className="bg-slate-100 px-2 py-0.5 rounded">
                        {videoMetadata.width}x{videoMetadata.height}
                      </span>
                      <span className="bg-slate-100 px-2 py-0.5 rounded font-bold text-slate-700">
                        {videoMetadata.fps.toFixed(1)} FPS
                      </span>
                    </div>
                  )}
                </div>

                {/* Video Player Display */}
                {isLoadingVideo ? (
                  <div className="flex-1 flex flex-col items-center justify-center py-20 bg-slate-900 rounded-xl">
                    <LoadingSpinner />
                    <p className="text-xs text-slate-400 mt-2">Đang tải video metadata...</p>
                  </div>
                ) : videoError ? (
                  <div className="flex-1 flex flex-col items-center justify-center py-20 bg-red-50 text-red-600 rounded-xl border border-red-200 p-6 text-center">
                    <p className="font-semibold text-sm mb-1">{videoError}</p>
                    <p className="text-xs text-gray-500">Vui lòng kiểm tra lại tên Video ID hoặc backend server.</p>
                  </div>
                ) : (
                  <div className="flex-1 flex flex-col justify-between space-y-2.5">
                    {/* Video Screen Box */}
                    <div className="bg-slate-950 rounded-xl p-2.5 flex flex-col items-center justify-center shadow-md border border-slate-800">
                      <VideoPlayer
                        videoId={videoName}
                        timestamp={timestamp}
                        onTimeUpdate={handleVideoTimeUpdate}
                        seekToTime={seekToTime}
                        className="w-auto max-w-full max-h-[44vh] 2xl:max-h-[50vh] object-contain rounded-lg shadow-sm"
                      />

                      {/* Frame Stepper Control Toolbar */}
                      <div className="w-full mt-2 pt-2 border-t border-slate-800 flex items-center justify-between px-2 text-slate-300">
                        <div className="flex items-center gap-1">
                          <button
                            type="button"
                            onClick={() => handleStepSeconds(-5)}
                            className="px-2 py-1 text-[11px] font-medium bg-slate-800 hover:bg-slate-700 text-slate-300 rounded transition-colors"
                            title="Lùi 5 giây"
                          >
                            -5s
                          </button>
                          <button
                            type="button"
                            onClick={() => handleStepSeconds(-1)}
                            className="px-2 py-1 text-[11px] font-medium bg-slate-800 hover:bg-slate-700 text-slate-300 rounded transition-colors"
                            title="Lùi 1 giây"
                          >
                            -1s
                          </button>
                          <button
                            type="button"
                            onClick={() => handleStepFrame(-1)}
                            className="px-2 py-1 text-[11px] font-semibold bg-blue-950 hover:bg-blue-900 text-blue-300 border border-blue-800/60 rounded transition-colors"
                            title="Lùi 1 Frame"
                          >
                            -1 Frame
                          </button>
                        </div>

                        <div className="text-center font-mono text-xs text-slate-300">
                          <span className="text-blue-400 font-bold">#{frameIdx || 0}</span>
                          <span className="text-slate-500 mx-1.5">|</span>
                          <span className="text-emerald-400 font-medium">{timestamp || "00:00"}</span>
                        </div>

                        <div className="flex items-center gap-1">
                          <button
                            type="button"
                            onClick={() => handleStepFrame(1)}
                            className="px-2 py-1 text-[11px] font-semibold bg-blue-950 hover:bg-blue-900 text-blue-300 border border-blue-800/60 rounded transition-colors"
                            title="Tiến 1 Frame"
                          >
                            +1 Frame
                          </button>
                          <button
                            type="button"
                            onClick={() => handleStepSeconds(1)}
                            className="px-2 py-1 text-[11px] font-medium bg-slate-800 hover:bg-slate-700 text-slate-300 rounded transition-colors"
                            title="Tiến 1 giây"
                          >
                            +1s
                          </button>
                          <button
                            type="button"
                            onClick={() => handleStepSeconds(5)}
                            className="px-2 py-1 text-[11px] font-medium bg-slate-800 hover:bg-slate-700 text-slate-300 rounded transition-colors"
                            title="Tiến 5 giây"
                          >
                            +5s
                          </button>
                        </div>
                      </div>
                    </div>

                    {/* Video Metadata Cards */}
                    {videoMetadata && (
                      <div className="p-2.5 bg-slate-50 border border-slate-200/80 rounded-xl">
                        <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 text-xs">
                          <div className="bg-white p-2 rounded-lg border border-slate-200/60 shadow-2xs">
                            <span className="text-slate-400 block text-[10px] uppercase font-bold tracking-wider">FPS</span>
                            <span className="font-bold text-slate-800 text-sm">{videoMetadata.fps.toFixed(2)}</span>
                          </div>
                          <div className="bg-white p-2 rounded-lg border border-slate-200/60 shadow-2xs">
                            <span className="text-slate-400 block text-[10px] uppercase font-bold tracking-wider">Duration</span>
                            <span className="font-bold text-slate-800 text-sm">{videoMetadata.duration.toFixed(1)}s</span>
                          </div>
                          <div className="bg-white p-2 rounded-lg border border-slate-200/60 shadow-2xs">
                            <span className="text-slate-400 block text-[10px] uppercase font-bold tracking-wider">Resolution</span>
                            <span className="font-bold text-slate-800 text-sm">{videoMetadata.width}x{videoMetadata.height}</span>
                          </div>
                          <div className="bg-white p-2 rounded-lg border border-slate-200/60 shadow-2xs">
                            <span className="text-slate-400 block text-[10px] uppercase font-bold tracking-wider">Total Frames</span>
                            <span className="font-bold text-slate-800 text-sm">{videoMetadata.frame_count}</span>
                          </div>
                          <div className="bg-white p-2 rounded-lg border border-slate-200/60 shadow-2xs">
                            <span className="text-slate-400 block text-[10px] uppercase font-bold tracking-wider">Codec</span>
                            <span className="font-bold text-slate-800 text-sm">{videoMetadata.codec}</span>
                          </div>
                        </div>
                      </div>
                    )}
                  </div>
                )}

              </div>
            ) : (
              <div className="bg-white rounded-xl border border-dashed border-slate-300 p-8 h-full flex flex-col items-center justify-center text-center shadow-xs">
                <div className="w-16 h-16 rounded-2xl bg-blue-50 text-blue-600 flex items-center justify-center mb-3 shadow-inner">
                  <Film className="w-8 h-8" />
                </div>
                <h3 className="text-base font-bold text-slate-800 mb-1">Video Player & Inspector</h3>
                <p className="text-xs text-slate-500 max-w-sm mb-4">
                  Nhập Video ID (8 ký tự) ở bảng bên trái hoặc chọn query file để phát video và chọn keyframe chính xác.
                </p>
                <div className="flex items-center gap-2">
                  <span className="text-[11px] text-slate-400">Gợi ý mẫu:</span>
                  <button
                    type="button"
                    onClick={() => setVideoName("K01_V006")}
                    className="px-2.5 py-1 text-xs font-mono font-semibold bg-slate-100 hover:bg-blue-50 hover:text-blue-600 text-slate-700 rounded-md border border-slate-200 transition-colors"
                  >
                    K01_V006
                  </button>
                  <button
                    type="button"
                    onClick={() => setVideoName("L01_V001")}
                    className="px-2.5 py-1 text-xs font-mono font-semibold bg-slate-100 hover:bg-blue-50 hover:text-blue-600 text-slate-700 rounded-md border border-slate-200 transition-colors"
                  >
                    L01_V001
                  </button>
                </div>
              </div>
            )}
          </div>

        </div>
      </div>
    </main>
  );
}

export default function CreateCSVPage() {
  return (
    <Suspense fallback={<LoadingSpinner />}>
      <CreateCSVContent />
    </Suspense>
  );
}
