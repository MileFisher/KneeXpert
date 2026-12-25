import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { applyNoteSignOff } from "@/lib/clinicalNote";
import {
  mockPatients,
  type Modality,
  type ModalityReportSnapshot,
  type Patient,
  type PatientReport,
  type ReportModelSnapshot,
  type SignedClinicalNote,
} from "@/data/patients";
import type { FusionResult } from "@/lib/diagnosticApi";
import { savePatientToDb, syncPatientsToDb } from "@/lib/diagnosticApi";
import { loadPatients, savePatients } from "@/lib/patientStorage";

export type ConfirmDiagnosisPayload = {
  /** The final grade: the AI's when confirmed, the doctor's when overridden. */
  grade: number;
  /**
   * What the AI said, kept separately so an override does not erase it. Without
   * it, AI-versus-doctor agreement cannot be measured from the record.
   */
  aiGrade: number;
  aiConfidence: number;
  findings: string[];
  diagnosisSummary: string;
  modality: Modality;
  view: string;
  region: string;
  inputFileName: string;
  modelUsed: string;
  inputImageDataUrl?: string | null;
  ensembleGradcamDataUrl?: string | null;
  modelResults?: ReportModelSnapshot[];
  modalitySnapshots?: ModalityReportSnapshot[];
  /** The orchestrator's result, when an X-ray and an MRI were combined. */
  fusion?: FusionResult;
  doctorOverride?: boolean;
  overrideNotes?: string;
};

export type ApplyAnalysisPayload = Omit<
  ConfirmDiagnosisPayload,
  "doctorOverride" | "overrideNotes" | "aiGrade"
> & {
  modalitySnapshots?: ModalityReportSnapshot[];
};

function buildInitialReport(p: Omit<Patient, "report"> & { report?: PatientReport | null }): PatientReport | null {
  const scan = p.scans.find(s => s.grade != null) ?? p.scans[0];
  if (!scan || p.grade == null || p.aiConfidence == null) return null;
  return {
    aiGrade: p.grade,
    aiConfidence: p.aiConfidence,
    finalGrade: p.grade,
    modality: scan.modality,
    view: scan.view ?? "",
    region: scan.region,
    inputFileName: `${scan.region}${scan.view ? ` · ${scan.view}` : ""}`,
    findings: [],
    diagnosisSummary: "",
    modelUsed: scan.modelUsed,
    doctorConfirmed: p.status === "confirmed",
    doctorOverride: false,
    updatedAt: p.lastVisit,
    version: p.status === "confirmed" ? 1 : 0,
  };
}

function hydratePatient(raw: Omit<Patient, "report"> & { report?: PatientReport | null }): Patient {
  return {
    ...raw,
    report: raw.report ?? buildInitialReport(raw),
  };
}

export type NewPatientInput = {
  name: string;
  age: number;
  gender: "Male" | "Female";
  bmi: number;
  history: string;
  symptoms: string;
  painLevel: number;
  modality: Modality;
  region: string;
  view?: string;
};

interface PatientContextValue {
  patients: Patient[];
  getPatient: (id: string) => Patient | undefined;
  addPatient: (input: NewPatientInput) => string;
  applyAnalysisResult: (patientId: string, payload: ApplyAnalysisPayload) => void;
  confirmDiagnosis: (patientId: string, payload: ConfirmDiagnosisPayload) => void;
  signOffClinicalNote: (patientId: string, note: SignedClinicalNote) => void;
}

const PatientContext = createContext<PatientContextValue | null>(null);

export function PatientProvider({ children }: { children: ReactNode }) {
  const [patients, setPatients] = useState<Patient[]>(() => {
    const stored = loadPatients();
    return (stored ?? mockPatients).map(hydratePatient);
  });

  useEffect(() => {
    let active = true;
    void syncPatientsToDb(patients).then(synced => {
      if (active && synced && synced.length > 0) {
        setPatients(synced.map(hydratePatient));
      }
    });
    return () => {
      active = false;
    };
    // Initial sync with backend SQLite on mount only
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    savePatients(patients);
  }, [patients]);

  const getPatient = useCallback(
    (id: string) => patients.find(p => p.id === id),
    [patients],
  );

  const addPatient = useCallback((input: NewPatientInput): string => {
    const today = new Date().toISOString().slice(0, 10);
    const id = `PT-${Date.now().toString(36).toUpperCase()}`;
    const scanId = `SCN-${id}-01`;
    const newPatient: Patient = {
      id,
      name: input.name,
      age: input.age,
      gender: input.gender,
      bmi: input.bmi,
      history: input.history,
      symptoms: input.symptoms,
      painLevel: input.painLevel,
      grade: null,
      aiConfidence: null,
      lastVisit: today,
      status: "pending",
      modality: input.modality,
      scans: [
        {
          id: scanId,
          modality: input.modality,
          date: today,
          view: input.view,
          region: input.region,
          grade: null,
          aiConfidence: null,
          modelUsed: "Pending",
          preprocessing: [],
        },
      ],
      timeline: [
        {
          date: today,
          type: "scan",
          summary: `${input.region} ${input.modality.toUpperCase()} uploaded. Awaiting analysis.`,
        },
      ],
      report: null,
    };
    setPatients(prev => [newPatient, ...prev]);
    void savePatientToDb(newPatient);
    return id;
  }, []);

  const applyAnalysisResult = useCallback((patientId: string, payload: ApplyAnalysisPayload) => {
    const today = new Date().toISOString().slice(0, 10);
    setPatients(prev =>
      prev.map(p => {
        if (p.id !== patientId) return p;
        const report: PatientReport = {
          aiGrade: payload.grade,
          aiConfidence: payload.aiConfidence,
          finalGrade: payload.grade,
          modality: payload.modality,
          view: payload.view,
          region: payload.region,
          inputFileName: payload.inputFileName,
          findings: payload.findings,
          diagnosisSummary: payload.diagnosisSummary,
          modelUsed: payload.modelUsed,
          inputImageDataUrl: payload.inputImageDataUrl,
          ensembleGradcamDataUrl: payload.ensembleGradcamDataUrl,
          modelResults: payload.modelResults,
          modalitySnapshots: payload.modalitySnapshots,
          fusion: payload.fusion,
          doctorConfirmed: false,
          doctorOverride: false,
          updatedAt: today,
          version: Math.max(1, (p.report?.version ?? 0)),
        };
        const updated: Patient = {
          ...p,
          grade: payload.grade,
          aiConfidence: payload.aiConfidence,
          status: payload.aiConfidence < 80 ? "flagged" : "analyzed",
          lastVisit: today,
          report,
          timeline: [
            {
              date: today,
              type: "diagnosis",
              summary: `AI Classification: Grade ${payload.grade} OA (${payload.aiConfidence.toFixed(1)}%) — pending review`,
              grade: payload.grade,
              confidence: payload.aiConfidence,
            },
            ...p.timeline.filter(t => t.type !== "diagnosis" || !t.summary.startsWith("AI Classification")),
          ],
        };
        void savePatientToDb(updated);
        return updated;
      }),
    );
  }, []);

  const confirmDiagnosis = useCallback((patientId: string, payload: ConfirmDiagnosisPayload) => {
    const today = new Date().toISOString().slice(0, 10);
    setPatients(prev =>
      prev.map(p => {
        if (p.id !== patientId) return p;
        const finalGrade = payload.grade;
        const nextVersion = (p.report?.version ?? 0) + 1;
        const report: PatientReport = {
          aiGrade: payload.aiGrade,
          aiConfidence: payload.aiConfidence,
          finalGrade,
          modality: payload.modality,
          view: payload.view,
          region: payload.region,
          inputFileName: payload.inputFileName,
          findings: payload.findings,
          diagnosisSummary: payload.diagnosisSummary,
          modelUsed: payload.modelUsed,
          inputImageDataUrl: payload.inputImageDataUrl ?? p.report?.inputImageDataUrl,
          ensembleGradcamDataUrl: payload.ensembleGradcamDataUrl ?? p.report?.ensembleGradcamDataUrl,
          modelResults: payload.modelResults ?? p.report?.modelResults,
          modalitySnapshots: payload.modalitySnapshots ?? p.report?.modalitySnapshots,
          fusion: payload.fusion ?? p.report?.fusion,
          // Confirming the grade must not discard notes already signed off.
          clinicalNotes: p.report?.clinicalNotes,
          doctorConfirmed: true,
          doctorOverride: payload.doctorOverride ?? false,
          overrideNotes: payload.overrideNotes,
          updatedAt: today,
          version: nextVersion,
        };
        const summary = payload.doctorOverride
          ? `Report v${nextVersion}: Grade ${finalGrade} OA (${payload.aiConfidence.toFixed(1)}%) — doctor override`
          : `Report v${nextVersion}: Grade ${finalGrade} OA (${payload.aiConfidence.toFixed(1)}%) — confirmed`;
        const updated: Patient = {
          ...p,
          grade: finalGrade,
          aiConfidence: payload.aiConfidence,
          status: payload.aiConfidence < 80 ? "flagged" : "confirmed",
          lastVisit: today,
          report,
          timeline: [
            { date: today, type: "report", summary, grade: finalGrade, confidence: payload.aiConfidence },
            ...p.timeline,
          ],
        };
        void savePatientToDb(updated);
        return updated;
      }),
    );
  }, []);

  /**
   * Record a clinician's verdict on an AI-generated clinical note.
   *
   * A separate action from `confirmDiagnosis` on purpose: accepting management
   * advice and agreeing with a severity grade are independent clinical
   * judgements, and a physician may well do one without the other. Both write
   * into the same `report` object, so there is still one source of truth.
   */
  const signOffClinicalNote = useCallback(
    (patientId: string, note: SignedClinicalNote) => {
      setPatients(prev =>
        prev.map(p => {
          if (p.id !== patientId || !p.report) return p;
          const updated = { ...p, report: applyNoteSignOff(p.report, note) };
          void savePatientToDb(updated);
          return updated;
        }),
      );
    },
    [],
  );

  const value = useMemo(
    () => ({
      patients,
      getPatient,
      addPatient,
      applyAnalysisResult,
      confirmDiagnosis,
      signOffClinicalNote,
    }),
    [
      patients,
      getPatient,
      addPatient,
      applyAnalysisResult,
      confirmDiagnosis,
      signOffClinicalNote,
    ],
  );

  return <PatientContext.Provider value={value}>{children}</PatientContext.Provider>;
}

export function usePatients() {
  const ctx = useContext(PatientContext);
  if (!ctx) throw new Error("usePatients must be used within PatientProvider");
  return ctx;
}
