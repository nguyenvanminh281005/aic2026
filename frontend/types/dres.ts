// DRES API Types

export interface DRESLoginRequest {
  username: string;
  password: string;
}

export interface DRESLoginResponse {
  id: string;
  username: string;
  role: "PARTICIPANT" | "ADMIN" | "VIEWER";
  sessionId: string;
}

export interface DRESEvaluation {
  id: string;
  name: string;
  type: "SYNCHRONOUS" | "ASYNCHRONOUS";
  status: "ACTIVE" | "INACTIVE" | "COMPLETED";
}

export interface DRESEvaluationListResponse {
  evaluations: DRESEvaluation[];
}

// KIS Answer
export interface KISAnswer {
  mediaItemName: string;
  start: string;
  end: string;
}

// QA Answer
export interface QAAnswer {
  text: string; // Format: QA-<ANSWER>-<VIDEO_ID>-<TIME(ms)>
}

// TRAKE Answer
export interface TRAKEAnswer {
  text: string; // Format: TR-<VIDEO_ID>-<FRAME_ID1>,<FRAME_ID2>,...
}

// Submit Request Body
export interface KISSubmitRequest {
  answerSets: [{
    answers: KISAnswer[];
  }];
}

export interface QASubmitRequest {
  answerSets: [{
    answers: QAAnswer[];
  }];
}

export interface TRAKESubmitRequest {
  answerSets: [{
    answers: TRAKEAnswer[];
  }];
}

export type DRESSubmitRequest = KISSubmitRequest | QASubmitRequest | TRAKESubmitRequest;

// Submit Response
export interface DRESSubmitResponse {
  status: string;
  description?: string;
  submission?: string;
}

// Query Type
export type DRESQueryType = "kis" | "qa" | "trake";

// UI State for submission
export interface SubmissionState {
  status: "idle" | "logging-in" | "fetching-evaluation" | "submitting" | "success" | "error";
  message: string;
  sessionId?: string;
  evaluationId?: string;
}
