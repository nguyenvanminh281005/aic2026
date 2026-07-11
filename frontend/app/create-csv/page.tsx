"use client";

import { useState, useEffect, useRef, Suspense } from "react";
import { useSearchParams } from "next/navigation";
import Card from "@/components/ui/Card";
import TextInput from "@/components/ui/TextInput";
import Button from "@/components/ui/Button";
import LoadingSpinner from "@/components/ui/LoadingSpinner";
import VideoPlayer from "@/components/search/VideoPlayer";
import { getVideoMetadata, VideoMetadata } from "@/lib/api/video";
import { QueryType, CSVConfig, CSVPreviewData } from "@/types/csv";
import { Download, Upload, ArrowLeft } from "lucide-react";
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

  // Convert timestamp to frame index (MM:SS format)
  const timestampToFrame = (ts: string): number => {
    if (!videoMetadata?.fps) return 0;
    const parts = ts.split(':');
    if (parts.length !== 2) return 0;
    const minutes = parseInt(parts[0]) || 0;
    const seconds = parseInt(parts[1]) || 0;
    const totalSeconds = minutes * 60 + seconds;
    return Math.floor(totalSeconds * videoMetadata.fps);
  };

  // Convert timestamp to seconds
  const timestampToSeconds = (ts: string): number => {
    const parts = ts.split(':');
    if (parts.length !== 2) return 0;
    const minutes = parseInt(parts[0]) || 0;
    const seconds = parseInt(parts[1]) || 0;
    return minutes * 60 + seconds;
  };

  // Convert seconds to timestamp string (MM:SS format)
  const secondsToTimestamp = (seconds: number): string => {
    const minutes = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${minutes.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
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

  return (
    <main className="h-full bg-gray-50 overflow-hidden">
      <div className="h-full px-4 sm:px-6 lg:px-8 py-4">
        <div className="h-full flex flex-col">
          {/* Header */}
          <div className="mb-4 flex-shrink-0">
            <Link
              href="/search"
              className="inline-flex items-center gap-2 text-blue-600 hover:text-blue-800 mb-2"
            >
              <ArrowLeft className="w-4 h-4" />
              Quay lại tìm kiếm
            </Link>
            <div className="flex items-center justify-between">
              <div>
                <h1 className="text-2xl font-bold text-gray-900">
                  Create CSV Submission
                </h1>
                <p className="text-sm text-gray-600 mt-1">
                  Tạo file CSV để nộp kết quả tìm kiếm
                </p>
              </div>
              
              {/* Upload Query Files */}
              <div>
                <label className="cursor-pointer inline-flex items-center gap-2 px-4 py-2 bg-blue-600 hover:bg-blue-700 text-white rounded-md text-sm font-semibold transition-colors">
                  <Upload className="w-4 h-4" />
                  Upload Query Files (.txt)
                  <input
                    type="file"
                    accept=".txt"
                    multiple
                    onChange={handleUploadQuery}
                    className="hidden"
                  />
                </label>
              </div>
            </div>

            {/* File Tabs */}
            {queryFiles.length > 0 && (
              <div className="mt-4">
                <div className="flex items-center gap-2 flex-wrap border-b border-gray-200 pb-2">
                  {queryFiles.map((file, index) => (
                    <div
                      key={index}
                      className={`flex items-center gap-1 px-3 py-1.5 text-sm font-medium rounded-t-md transition-colors ${
                        activeFileIndex === index
                          ? 'bg-blue-600 text-white'
                          : 'bg-gray-200 text-gray-700 hover:bg-gray-300'
                      }`}
                    >
                      <button
                        onClick={() => handleSwitchFile(index)}
                        className="flex-1"
                      >
                        {file.name}
                      </button>
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          handleDeleteFile(index);
                        }}
                        className="ml-1 hover:bg-red-500 hover:bg-opacity-20 rounded p-0.5 transition-colors"
                        title="Delete file"
                      >
                        <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
                        </svg>
                      </button>
                    </div>
                  ))}
                </div>
                
                {/* Query Text Display */}
                {queryFiles[activeFileIndex] && (
                  <div className="mt-2 p-3 bg-gray-50 rounded-md border border-gray-200">
                    <p className="text-xs font-semibold text-gray-700 mb-1">Query Content:</p>
                    <p className="text-sm text-gray-900 font-mono whitespace-pre-wrap break-all">
                      {queryFiles[activeFileIndex].content}
                    </p>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Main Content */}
          <div className="flex-1 grid grid-cols-1 lg:grid-cols-4 gap-4 overflow-hidden">
            {/* Left Sidebar - 1/4 */}
            <aside className="lg:col-span-1 h-full overflow-y-auto">
              <Card className="p-4 h-full">
                <h2 className="text-lg font-bold text-gray-900 mb-4">Configuration</h2>

                {/* Query Type */}
                <div className="mb-4">
                  <label className="block text-sm font-medium text-gray-700 mb-2">
                    Query Type
                  </label>
                  <select
                    value={queryType}
                    onChange={(e) => setQueryType(e.target.value as QueryType)}
                    className="w-full px-3 py-2 border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500 text-gray-900"
                  >
                    <option value="kis">KIS (Keyframe Image Search)</option>
                    <option value="qa">Q&A (Question Answer)</option>
                    <option value="trake">TRAKE (Temporal Action)</option>
                  </select>
                </div>

                {/* Video Name */}
                <div className="mb-4">
                  <TextInput
                    label="Video Name (8 chars)"
                    value={videoName}
                    onChange={(e) => setVideoName(e.target.value)}
                    placeholder="K01_V006"
                  />
                  {isLoadingVideo && (
                    <p className="text-xs text-blue-600 mt-1">Loading video...</p>
                  )}
                  {videoError && (
                    <p className="text-xs text-red-600 mt-1">{videoError}</p>
                  )}
                </div>

                {/* Frame Index & Timestamp - 2 columns */}
                <div className="mb-4 grid grid-cols-2 gap-2">
                  <TextInput
                    label="Frame Index"
                    type="number"
                    value={frameIdx}
                    onChange={(e) => handleFrameIdxChange(e.target.value)}
                    placeholder="0"
                  />
                  <TextInput
                    label="Timestamp (MM:SS)"
                    value={timestamp}
                    onChange={(e) => handleTimestampChange(e.target.value)}
                    placeholder="00:00"
                  />
                </div>

                {/* Answer (QA only) */}
                {queryType === "qa" && (
                  <div className="mb-4">
                    <TextInput
                      label="Answer"
                      value={answer}
                      onChange={(e) => setAnswer(e.target.value)}
                      placeholder="Enter answer"
                    />
                  </div>
                )}

                {/* TRAKE Inputs (TRAKE only) */}
                {queryType === "trake" && (
                  <div className="mb-4">
                    <div className="mb-2">
                      <label className="block text-sm font-medium text-gray-700 mb-2">
                        Number of TRAKE Columns
                      </label>
                      <input
                        type="number"
                        min="1"
                        max="10"
                        value={trakeColumns}
                        onChange={(e) => handleTrakeColumnsChange(e.target.value)}
                        className="w-full px-3 py-2 border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500 text-gray-900"
                        placeholder="3"
                      />
                    </div>
                    
                    {/* TRAKE Frame Inputs */}
                    <div className="space-y-2">
                      <label className="block text-sm font-medium text-gray-700">
                        TRAKE Frame Values
                      </label>
                      {trakeFrames.map((frameValue, index) => (
                        <TextInput
                          key={index}
                          label={`TRAKE ${index + 1}`}
                          type="number"
                          value={frameValue}
                          onChange={(e) => handleTrakeFrameChange(index, e.target.value)}
                          placeholder={`Frame ${index + 1}`}
                        />
                      ))}
                    </div>
                  </div>
                )}

                {/* Frame Increment & Number of Rows - 2 columns */}
                <div className="mb-4 grid grid-cols-2 gap-2">
                  <div>
                    <TextInput
                      label="Frame Increment"
                      type="number"
                      value={increment}
                      onChange={(e) => setIncrement(e.target.value)}
                      placeholder="30"
                    />
                    {videoMetadata?.fps && (
                      <p className="text-xs text-gray-500 mt-1">
                        FPS: {Math.round(videoMetadata.fps)}
                      </p>
                    )}
                  </div>
                  <TextInput
                    label="Number of Rows"
                    type="number"
                    value={numRows}
                    onChange={(e) => setNumRows(e.target.value)}
                    placeholder="10"
                  />
                </div>

                {/* Export Button */}
                <Button
                  onClick={handleExportCSV}
                  className="w-10 h-10 bg-green-600 hover:bg-green-700 flex items-center justify-center p-0"
                >
                  <Download className="w-10 h-10" />
                </Button>

                {/* CSV Preview - Moved here */}
                <div className="mt-4">
                  <h3 className="text-sm font-semibold text-gray-900 mb-2">CSV Preview</h3>
                  <div className="overflow-x-auto overflow-y-auto max-h-96 border border-gray-200 rounded-md">
                    <table className="min-w-full divide-y divide-gray-200 text-xs">
                      <thead className="bg-gray-50 sticky top-0">
                        <tr>
                          {csvPreview.headers.map((header, idx) => (
                            <th
                              key={idx}
                              className="px-2 py-1.5 text-left text-xs font-medium text-gray-500 uppercase tracking-wider"
                            >
                              {header}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody className="bg-white divide-y divide-gray-200">
                        {csvPreview.rows.map((row, rowIdx) => (
                          <tr key={rowIdx} className={rowIdx % 2 === 0 ? 'bg-white' : 'bg-gray-50'}>
                            {row.map((cell, cellIdx) => (
                              <td
                                key={cellIdx}
                                className="px-2 py-1.5 whitespace-nowrap text-gray-900"
                              >
                                {queryType === "qa" && cellIdx === 2 ? `"${cell}"` : cell}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  {csvPreview.rows.length > 0 && (
                    <p className="text-xs text-gray-500 mt-1">
                      Total: {csvPreview.rows.length} rows
                    </p>
                  )}
                </div>
              </Card>
            </aside>

            {/* Right Content - 3/4 */}
            <section className="lg:col-span-3 h-full overflow-y-auto">
              {/* Video Player */}
              {videoName.length >= 8 && (
                <Card className="p-4">
                  <h2 className="text-lg font-semibold text-gray-900 mb-3">Video Preview</h2>
                  {isLoadingVideo ? (
                    <div className="flex justify-center py-20">
                      <LoadingSpinner />
                    </div>
                  ) : videoError ? (
                    <div className="text-center py-20 text-red-600">
                      <p>{videoError}</p>
                    </div>
                  ) : (
                    <div>
                      <VideoPlayer
                        videoId={videoName}
                        timestamp={timestamp}
                        onTimeUpdate={handleVideoTimeUpdate}
                        seekToTime={seekToTime}
                        className="w-full"
                      />
                      
                      {/* Video Metadata - Below video */}
                      {videoMetadata && (
                        <div className="mt-4 p-3 bg-blue-50 rounded-md">
                          <h3 className="text-sm font-semibold text-gray-900 mb-2">Video Information</h3>
                          <div className="grid grid-cols-2 md:grid-cols-3 gap-3 text-sm text-gray-700">
                            <div>
                              <span className="font-medium">FPS:</span> {videoMetadata.fps.toFixed(2)}
                            </div>
                            <div>
                              <span className="font-medium">Duration:</span> {videoMetadata.duration.toFixed(2)}s
                            </div>
                            <div>
                              <span className="font-medium">Resolution:</span> {videoMetadata.width}x{videoMetadata.height}
                            </div>
                            <div>
                              <span className="font-medium">Frames:</span> {videoMetadata.frame_count}
                            </div>
                            <div>
                              <span className="font-medium">Codec:</span> {videoMetadata.codec}
                            </div>
                          </div>
                        </div>
                      )}
                    </div>
                  )}
                </Card>
              )}
            </section>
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
