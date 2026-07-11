// DRES API Client Functions

import {
  DRESLoginRequest,
  DRESLoginResponse,
  DRESEvaluation,
  DRESSubmitRequest,
  DRESSubmitResponse,
} from "@/types/dres";

const DRES_BASE_URL = "https://eventretrieval.oj.io.vn";

/**
 * Login to DRES system to get sessionId
 */
export async function dresLogin(
  username: string,
  password: string
): Promise<DRESLoginResponse> {
  const url = `${DRES_BASE_URL}/api/v2/login`;
  
  const body: DRESLoginRequest = {
    username,
    password,
  };

  const response = await fetch(url, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(body),
  });

  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(`Login failed: ${response.status} - ${errorText}`);
  }

  const data: DRESLoginResponse = await response.json();
  return data;
}

/**
 * Get list of evaluations
 */
export async function dresGetEvaluations(
  sessionId: string
): Promise<DRESEvaluation[]> {
  const url = `${DRES_BASE_URL}/api/v2/client/evaluation/list?session=${encodeURIComponent(sessionId)}`;

  const response = await fetch(url, {
    method: "GET",
    headers: {
      "Content-Type": "application/json",
    },
  });

  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(`Failed to get evaluations: ${response.status} - ${errorText}`);
  }

  const data: DRESEvaluation[] = await response.json();
  return data;
}

/**
 * Submit answer to DRES
 */
export async function dresSubmitAnswer(
  evaluationId: string,
  sessionId: string,
  submitRequest: DRESSubmitRequest
): Promise<DRESSubmitResponse> {
  const url = `${DRES_BASE_URL}/api/v2/submit/${evaluationId}?session=${encodeURIComponent(sessionId)}`;

  const response = await fetch(url, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(submitRequest),
  });

  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(`Submit failed: ${response.status} - ${errorText}`);
  }

  const data: DRESSubmitResponse = await response.json();
  return data;
}
