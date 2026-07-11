"use client";

import { useState, useEffect, useRef, Suspense } from "react";
import { useSearchParams } from "next/navigation";
import Card from "@/components/ui/Card";
import TextInput from "@/components/ui/TextInput";
import Button from "@/components/ui/Button";
import LoadingSpinner from "@/components/ui/LoadingSpinner";
import VideoPlayer from "@/components/search/VideoPlayer";
import { dresLogin, dresGetEvaluations, dresSubmitAnswer } from "@/lib/api/dres";
import {
  DRESQueryType,
  SubmissionState,
  KISSubmitRequest,
  QASubmitRequest,
  TRAKESubmitRequest,
} from "@/types/dres";
import { getVideoMetadata, VideoMetadata } from "@/lib/api/video";
import { ArrowLeft, Send, CheckCircle, XCircle, AlertCircle, Plus, Trash2 } from "lucide-react";
import Link from "next/link";

// Hardcoded credentials
const TEAM_USERNAME = "team022";
const TEAM_PASSWORD = "MWbdydzFjj";

// TRAKE Frame Entry
interface TRAKEFrame {
  frameIdx: string;
  timestamp: string;
}

function SubmitResultContent() {
  const searchParams = useSearchParams();
  const initialVideoId = searchParams.get("video_id") || "";
  const initialFrameIdx = searchParams.get("frame_idx") || "";
  const initialTimestamp = searchParams.get("timestamp") || "";

  // Form states
  const [queryType, setQueryType] = useState<DRESQueryType>("kis");
  const [videoName, setVideoName] = useState(initialVideoId);
  const [frameIdx, setFrameIdx] = useState(initialFrameIdx);
  const [timestamp, setTimestamp] = useState(initialTimestamp);
  const [answer, setAnswer] = useState("");
  const [trakeFramesList, setTrakeFramesList] = useState<TRAKEFrame[]>([
    { frameIdx: "0", timestamp: "00:00" },
    { frameIdx: "30", timestamp: "00:01" },
    { frameIdx: "60", timestamp: "00:02" },
  ]);

  // Video metadata
  const [videoMetadata, setVideoMetadata] = useState<VideoMetadata | null>(null);
  const [isLoadingVideo, setIsLoadingVideo] = useState(false);
  const [videoError, setVideoError] = useState<string | null>(null);

  // Track seek time to pass to video player
  const [seekToTime, setSeekToTime] = useState<number | undefined>(undefined);
  const lastUserInputRef = useRef<'frame' | 'timestamp' | 'video' | null>(null);
  const lastTrakeIndexRef = useRef<number>(0); // Track which TRAKE frame was last edited

  // Submission state
  const [submissionState, setSubmissionState] = useState<SubmissionState>({
    status: "idle",
    message: "",
  });

  // Auto-login on mount
  useEffect(() => {
    autoLogin();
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

  const autoLogin = async () => {
    try {
      setSubmissionState({
        status: "logging-in",
        message: "Đang đăng nhập vào hệ thống DRES...",
      });

      console.log("🔐 Auto-logging in as:", TEAM_USERNAME);
      
      const loginResponse = await dresLogin(TEAM_USERNAME, TEAM_PASSWORD);
      
      console.log("✅ Login successful, sessionId:", loginResponse.sessionId);
      
      setSubmissionState({
        status: "fetching-evaluation",
        message: "Đang lấy thông tin cuộc thi...",
        sessionId: loginResponse.sessionId,
      });

      // Get evaluation ID
      const evaluations = await dresGetEvaluations(loginResponse.sessionId);
      
      if (evaluations.length === 0) {
        throw new Error("Không tìm thấy cuộc thi nào đang hoạt động");
      }

      // Find active evaluation
      const activeEvaluation = evaluations.find(e => e.status === "ACTIVE");
      const evaluationId = activeEvaluation?.id || evaluations[0].id;
      
      console.log("📋 Evaluation ID:", evaluationId);

      setSubmissionState({
        status: "idle",
        message: `✅ Đã đăng nhập thành công! Sẵn sàng nộp bài.`,
        sessionId: loginResponse.sessionId,
        evaluationId: evaluationId,
      });

    } catch (error: any) {
      console.error("❌ Auto-login failed:", error);
      setSubmissionState({
        status: "error",
        message: `Lỗi đăng nhập: ${error.message}`,
      });
    }
  };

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

  // Convert timestamp (MM:SS) to milliseconds
  const timestampToMs = (ts: string): string => {
    const parts = ts.split(':');
    if (parts.length !== 2) return "0";
    const minutes = parseInt(parts[0]) || 0;
    const seconds = parseInt(parts[1]) || 0;
    const totalSeconds = minutes * 60 + seconds;
    return (totalSeconds * 1000).toString();
  };

  // Handle video time update (when user seeks/plays video)
  const handleVideoTimeUpdate = (currentTime: number) => {
    if (lastUserInputRef.current === 'frame' || lastUserInputRef.current === 'timestamp') {
      lastUserInputRef.current = null;
      return;
    }
    
    lastUserInputRef.current = 'video';
    const newTimestamp = secondsToTimestamp(currentTime);
    const newFrameIdx = secondsToFrame(currentTime);
    
    // Update based on query type
    if (queryType === 'trake') {
      // Update the last edited TRAKE frame
      const newList = [...trakeFramesList];
      const index = Math.min(lastTrakeIndexRef.current, newList.length - 1);
      newList[index] = {
        frameIdx: newFrameIdx.toString(),
        timestamp: newTimestamp,
      };
      setTrakeFramesList(newList);
    } else {
      // Update KIS/QA frames
      setTimestamp(newTimestamp);
      setFrameIdx(newFrameIdx.toString());
    }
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
        setSeekToTime(newSeconds);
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
      setSeekToTime(seconds);
    }
  };

  // TRAKE frame handlers
  const handleTrakeFrameIdxChange = (index: number, value: string) => {
    lastUserInputRef.current = 'frame';
    lastTrakeIndexRef.current = index; // Track which TRAKE frame is being edited
    
    const newList = [...trakeFramesList];
    newList[index].frameIdx = value;
    
    if (videoMetadata?.fps && value) {
      const frame = parseInt(value);
      if (!isNaN(frame) && frame >= 0) {
        const newTimestamp = frameToTimestamp(frame);
        const newSeconds = frameToSeconds(frame);
        newList[index].timestamp = newTimestamp;
        setSeekToTime(newSeconds); // Seek video to this position
      }
    }
    setTrakeFramesList(newList);
  };

  const handleTrakeTimestampChange = (index: number, value: string) => {
    lastUserInputRef.current = 'timestamp';
    lastTrakeIndexRef.current = index; // Track which TRAKE frame is being edited
    
    const newList = [...trakeFramesList];
    newList[index].timestamp = value;
    
    if (videoMetadata?.fps) {
      const frame = timestampToFrame(value);
      const seconds = timestampToSeconds(value);
      newList[index].frameIdx = frame.toString();
      setSeekToTime(seconds); // Seek video to this position
    }
    setTrakeFramesList(newList);
  };

  const addTrakeFrame = () => {
    setTrakeFramesList([...trakeFramesList, { frameIdx: "0", timestamp: "00:00" }]);
  };

  const removeTrakeFrame = (index: number) => {
    if (trakeFramesList.length > 1) {
      setTrakeFramesList(trakeFramesList.filter((_, i) => i !== index));
    }
  };

  // Handle submit
  const handleSubmit = async () => {
    if (!videoName) {
      alert("Vui lòng nhập tên video");
      return;
    }

    if (!submissionState.sessionId || !submissionState.evaluationId) {
      alert("Chưa đăng nhập hoặc chưa có evaluation ID. Vui lòng thử lại.");
      autoLogin();
      return;
    }

    try {
      setSubmissionState({
        ...submissionState,
        status: "submitting",
        message: "Đang nộp kết quả...",
      });

      let submitRequest: KISSubmitRequest | QASubmitRequest | TRAKESubmitRequest;

      if (queryType === "kis") {
        // KIS format
        const startMs = timestamp ? timestampToMs(timestamp) : (parseInt(frameIdx) * 33).toString(); // Assume 30fps
        const endMs = startMs; // Same as start for single frame
        
        submitRequest = {
          answerSets: [{
            answers: [{
              mediaItemName: videoName,
              start: startMs,
              end: endMs,
            }]
          }]
        };
      } else if (queryType === "qa") {
        // QA format: QA-<ANSWER>-<VIDEO_ID>-<TIME(ms)>
        if (!answer) {
          alert("Vui lòng nhập câu trả lời cho QA");
          return;
        }
        const timeMs = timestamp ? timestampToMs(timestamp) : (parseInt(frameIdx) * 33).toString();
        const qaText = `QA-${answer}-${videoName}-${timeMs}`;
        
        submitRequest = {
          answerSets: [{
            answers: [{
              text: qaText,
            }]
          }]
        };
      } else {
        // TRAKE format: TR-<VIDEO_ID>-<FRAME_ID1>,<FRAME_ID2>,...
        if (trakeFramesList.length === 0) {
          alert("Vui lòng nhập ít nhất 1 frame cho TRAKE");
          return;
        }
        const frameIds = trakeFramesList.map(f => f.frameIdx).join(',');
        const trakeText = `TR-${videoName}-${frameIds}`;
        
        submitRequest = {
          answerSets: [{
            answers: [{
              text: trakeText,
            }]
          }]
        };
      }

      console.log("📤 Submitting:", submitRequest);

      const response = await dresSubmitAnswer(
        submissionState.evaluationId,
        submissionState.sessionId,
        submitRequest
      );

      console.log("✅ Submit response:", response);

      setSubmissionState({
        ...submissionState,
        status: "success",
        message: `✅ Nộp bài thành công! ${response.description || ""}`,
      });

    } catch (error: any) {
      console.error("❌ Submit failed:", error);
      setSubmissionState({
        ...submissionState,
        status: "error",
        message: `❌ Lỗi nộp bài: ${error.message}`,
      });
    }
  };

  // Render status icon
  const renderStatusIcon = () => {
    switch (submissionState.status) {
      case "logging-in":
      case "fetching-evaluation":
      case "submitting":
        return <LoadingSpinner />;
      case "success":
        return <CheckCircle className="w-8 h-8 text-green-600" />;
      case "error":
        return <XCircle className="w-8 h-8 text-red-600" />;
      default:
        return <AlertCircle className="w-8 h-8 text-blue-600" />;
    }
  };

  const isSubmitDisabled = 
    submissionState.status === "logging-in" ||
    submissionState.status === "fetching-evaluation" ||
    submissionState.status === "submitting" ||
    !submissionState.sessionId ||
    !submissionState.evaluationId;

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
                  Submit Result to DRES
                </h1>
                <p className="text-sm text-gray-600 mt-1">
                  Nộp kết quả tìm kiếm vào hệ thống chấm điểm tự động
                </p>
              </div>
            </div>

            {/* Status Card - Compact */}
            <Card className="p-4 mt-4">
              <div className="flex items-center gap-3">
                <div className="flex-shrink-0">
                  {renderStatusIcon()}
                </div>
                <div className="flex-1 min-w-0">
                  <h2 className="text-sm font-semibold text-gray-900">
                    Trạng thái: <span className={`${
                      submissionState.status === "error" ? "text-red-600" :
                      submissionState.status === "success" ? "text-green-600" :
                      "text-blue-600"
                    }`}>
                      {submissionState.message}
                    </span>
                  </h2>
                  {submissionState.sessionId && submissionState.evaluationId && (
                    <p className="text-xs text-gray-500 mt-1">
                      Session: {submissionState.sessionId.substring(0, 12)}... | Evaluation: {submissionState.evaluationId}
                    </p>
                  )}
                </div>
              </div>
            </Card>
          </div>

          {/* Main Content */}
          <div className="flex-1 grid grid-cols-1 lg:grid-cols-4 gap-4 overflow-hidden">
            {/* Left Sidebar - 1/4 */}
            <aside className="lg:col-span-1 h-full overflow-y-auto">
              <Card className="p-4 h-full">
                <h2 className="text-lg font-bold text-gray-900 mb-4">Configuration</h2>

                {/* Query Type & Video Name - 2 columns */}
                <div className="mb-4 grid grid-cols-2 gap-2">
                  <div>
                    <label className="block text-sm font-medium text-gray-700 mb-2">
                      Loại truy vấn
                    </label>
                    <select
                      value={queryType}
                      onChange={(e) => setQueryType(e.target.value as DRESQueryType)}
                      className="w-full px-3 py-2 border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500 text-gray-900 text-sm"
                    >
                      <option value="kis">KIS</option>
                      <option value="qa">Q&A</option>
                      <option value="trake">TRAKE</option>
                    </select>
                  </div>
                  <div>
                    <TextInput
                      label="Video ID"
                      value={videoName}
                      onChange={(e) => setVideoName(e.target.value)}
                      placeholder="K01_V006"
                    />
                    {isLoadingVideo && (
                      <p className="text-xs text-blue-600 mt-1">Loading...</p>
                    )}
                    {videoError && (
                      <p className="text-xs text-red-600 mt-1">{videoError}</p>
                    )}
                  </div>
                </div>

                {/* KIS & QA inputs */}
                {(queryType === "kis" || queryType === "qa") && (
                  <div className="mb-4">
                    <div className="grid grid-cols-2 gap-2 mb-2">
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
                  </div>
                )}

                {/* QA Answer */}
                {queryType === "qa" && (
                  <div className="mb-4">
                    <TextInput
                      label="Câu trả lời"
                      value={answer}
                      onChange={(e) => setAnswer(e.target.value)}
                      placeholder="Nhập câu trả lời"
                    />
                  </div>
                )}

                {/* TRAKE Frames List */}
                {queryType === "trake" && (
                  <div className="mb-4">
                    <div className="flex items-center justify-between mb-2">
                      <label className="block text-sm font-medium text-gray-700">
                        TRAKE Frames ({trakeFramesList.length})
                      </label>
                      <Button
                        onClick={addTrakeFrame}
                        className="px-2 py-1 text-xs bg-green-600 hover:bg-green-700 flex items-center gap-1"
                      >
                        <Plus className="w-3 h-3" />
                        Thêm
                      </Button>
                    </div>
                    
                    <div className="space-y-2 max-h-96 overflow-y-auto">
                      {trakeFramesList.map((trakeFrame, index) => (
                        <div key={index} className="p-2 bg-gray-50 rounded-md border border-gray-200">
                          <div className="flex items-center justify-between mb-1">
                            <span className="text-xs font-semibold text-gray-700">
                              TRAKE #{index + 1}
                            </span>
                            {trakeFramesList.length > 1 && (
                              <button
                                onClick={() => removeTrakeFrame(index)}
                                className="text-red-600 hover:text-red-800 p-1"
                                title="Xóa frame"
                              >
                                <Trash2 className="w-3 h-3" />
                              </button>
                            )}
                          </div>
                          <div className="grid grid-cols-2 gap-2">
                            <TextInput
                              label="Frame"
                              type="number"
                              value={trakeFrame.frameIdx}
                              onChange={(e) => handleTrakeFrameIdxChange(index, e.target.value)}
                              placeholder="0"
                            />
                            <TextInput
                              label="Time"
                              value={trakeFrame.timestamp}
                              onChange={(e) => handleTrakeTimestampChange(index, e.target.value)}
                              placeholder="00:00"
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {/* Submit Button */}
                <div className="mt-6">
                  <Button
                    onClick={handleSubmit}
                    disabled={isSubmitDisabled}
                    className={`w-full flex items-center justify-center gap-2 ${
                      isSubmitDisabled
                        ? "bg-gray-400 cursor-not-allowed"
                        : "bg-blue-600 hover:bg-blue-700"
                    }`}
                  >
                    <Send className="w-5 h-5" />
                    Nộp kết quả
                  </Button>
                </div>

                {/* Help Text */}
                <div className="mt-4 p-3 bg-blue-50 rounded-md">
                  <h3 className="text-xs font-semibold text-blue-900 mb-1">
                    📌 Hướng dẫn
                  </h3>
                  <ul className="text-xs text-blue-800 space-y-0.5">
                    <li>• Auto-login: <strong>{TEAM_USERNAME}</strong></li>
                    <li>• Chọn loại query (KIS/QA/TRAKE)</li>
                    <li>• Điền thông tin video và frame</li>
                    <li>• Nhấn &quot;Nộp kết quả&quot;</li>
                  </ul>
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
                      
                      {/* Video Metadata */}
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

export default function SubmitResultPage() {
  return (
    <Suspense fallback={<LoadingSpinner />}>
      <SubmitResultContent />
    </Suspense>
  );
}
