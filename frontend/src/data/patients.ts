import type { FusionResult, NoteModality } from "@/lib/diagnosticApi";
import mockPatientsData from "./mockPatients.json";

export type Modality = "xray" | "mri";

export interface ScanEntry {
  id: string;
  modality: Modality;
  date: string;
  view?: string; // AP, Lateral, Sagittal, Coronal, Axial
  region: string;
  grade: number | null;
  aiConfidence: number | null;
  modelUsed: string;
  artifactRemoval?: {
    applied: boolean;
    method: string; // "Swin-UNet" | "none"
    dataset: string; // "KMAR-50K" | "N/A"
    qualityScore: number; // 0-100 post-enhancement quality
  };
  preprocessing: string[];
}

export interface TimelineEntry {
  date: string;
  type: "scan" | "diagnosis" | "note" | "report";
  summary: string;
  grade?: number;
  confidence?: number;
}

export interface ReportModelSnapshot {
  modelId: string;
  displayName: string;
  grade: number;
  confidence: number;
  gradcamDataUrl: string | null;
}

/** Per-modality snapshot stored after batch or multi-modality analysis. */
export interface ModalityReportSnapshot {
  modality: Modality;
  grade: number;
  confidence: number;
  findings: string[];
  modelUsed: string;
  inputFileName: string;
  view: string;
  inputImageDataUrl?: string | null;
  ensembleGradcamDataUrl?: string | null;
  modelResults?: ReportModelSnapshot[];
}

/** One living report per patient — updated when the doctor confirms AI feedback. */
export interface PatientReport {
  aiGrade: number;
  aiConfidence: number;
  finalGrade: number;
  modality: Modality;
  view: string;
  region: string;
  inputFileName: string;
  findings: string[];
  diagnosisSummary: string;
  modelUsed: string;
  inputImageDataUrl?: string | null;
  ensembleGradcamDataUrl?: string | null;
  modelResults?: ReportModelSnapshot[];
  /** Full per-modality outputs when batch or joint analysis ran. */
  modalitySnapshots?: ModalityReportSnapshot[];
  doctorConfirmed: boolean;
  doctorOverride: boolean;
  overrideNotes?: string;
  /**
   * AI-generated clinical notes, at most one per modality (latest wins).
   *
   * An array rather than a single field because a note is per-study while the
   * report is per-patient: a single field would lose the X-ray note when the MRI
   * is analysed. Mirrors `modalitySnapshots` above, which solves the same
   * problem on this type.
   */
  clinicalNotes?: SignedClinicalNote[];
  /** The orchestrator's result when a batch combined an X-ray and an MRI. */
  fusion?: FusionResult;
  updatedAt: string;
  version: number;
}

export type NoteReviewStatus = "pending" | "accepted" | "edited" | "rejected";

/**
 * An AI-generated clinical note and the clinician's verdict on it.
 *
 * `generatedText` is never mutated. A clinician's edit goes in `reviewedText`,
 * so it stays possible to show what the model wrote alongside what was actually
 * approved — which is what makes the human-in-the-loop claim auditable rather
 * than merely asserted.
 */
export interface SignedClinicalNote {
  noteId: string;
  modality: NoteModality;
  /** Verbatim model output. Never edited. */
  generatedText: string;
  /** Clinician's revision. Only set when `status` is "edited". */
  reviewedText?: string;
  nextSteps: string[];
  status: NoteReviewStatus;
  /** 0–1 entailment score, or null when the note was withheld. */
  groundingScore: number | null;
  gateAttempts: number;
  /** Why the note was withheld, when it was. */
  fallbackReason: string | null;
  /** Model and host, e.g. "meditron3-8b via Ollama". Null when withheld. */
  generatedBy: string | null;
  citations: NoteCitation[];
  generatedAt: string;
  reviewedBy?: string;
  reviewedAt?: string;
  rejectionReason?: string;
}

export interface NoteCitation {
  passageId: string;
  source: string;
  url?: string | null;
}

export interface Patient {
  id: string;
  name: string;
  age: number;
  gender: "Male" | "Female";
  bmi: number;
  history: string;
  symptoms: string;
  painLevel: number;
  grade: number | null;
  aiConfidence: number | null;
  lastVisit: string;
  status: "pending" | "analyzed" | "confirmed" | "flagged";
  modality: Modality;
  scans: ScanEntry[];
  timeline: TimelineEntry[];
  report?: PatientReport | null;
}

export const mockPatients: Patient[] = mockPatientsData as Patient[];
