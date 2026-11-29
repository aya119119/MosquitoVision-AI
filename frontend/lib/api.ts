export const API_URL =
  process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";

export interface Detection {
  model_version: string;
  confidence_threshold: number;
  /** Coordinates are fractions (0-1) of the upright image, most confident box first. */
  boxes: { x0: number; y0: number; x1: number; y1: number; confidence: number }[];
}

export interface Prediction {
  observation_id: string;
  prediction_id: string;
  image_url: string;
  model_version: string;
  location_consent?: boolean;
  latitude: number | null;
  longitude: number | null;
  predicted_label: "Aedes" | "Anopheles" | "Culex";
  confidence: number;
  probabilities: Record<string, number>;
  decision: "approved" | "corrected" | "rejected" | null;
  verified_label: string | null;
  comment: string | null;
  expert_id: string | null;
  created_at: string;
  model_output: {
    detection?: Detection | null;
    classifier_v2?: { status: string; label?: string; top_probability?: number; review_recommended?: boolean; reason?: string };
    segmentation?: { status: string; area_share?: number; reason?: string };
  };
}

export interface Verification {
  verification_id: string;
  prediction_id: string;
  expert_id: string;
  decision: "approved" | "corrected" | "rejected";
  verified_label: string | null;
  comment: string | null;
  created_at: string;
}

export interface Summary {
  observations: number;
  ai_predictions: number;
  expert_verifications: number;
  pending_expert_review: number;
}

export async function apiRequest<T>(
  path: string,
  options: RequestInit = {},
): Promise<T> {
  const response = await fetch(`${API_URL}${path}`, options);
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as
      | { detail?: string }
      | null;
    throw new Error(body?.detail ?? `Request failed (${response.status}).`);
  }
  return (await response.json()) as T;
}
