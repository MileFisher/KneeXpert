import { useCallback, useEffect, useMemo, useState } from "react";
import { AlertTriangle, CheckCircle2, Download, Loader2, Settings } from "lucide-react";
import { toast } from "sonner";

import { ClinicalNotePanel } from "./ClinicalNotePanel";
import type { ClinicalNoteViewState } from "./ClinicalNotePanel";
import { useClinicalNote } from "@/hooks/useClinicalNote";
import { usePatients } from "@/context/PatientContext";
import type { Patient, SignedClinicalNote } from "@/data/patients";
import {
  fetchLlmConfig,
  fetchLocalLlmInstallStatus,
  triggerLocalLlmInstall,
  type ClinicalNoteRequest,
  type LlmConfigResponse,
  type LlmInstallState,
  type MriPredictResponse,
  type NoteModality,
  type StudyResult,
} from "@/lib/diagnosticApi";

/**
 * Wiring for the clinical-note panel: builds the request, runs the query, and
 * records a clinician's verdict.
 *
 * Kept out of `DiagnosticsPage` so that page gains only a mount point. The
 * panel itself stays presentational and therefore testable without a provider.
 */

type Props = {
  patient: Patient;
  modality: NoteModality;
  grade: number;
  confidence: number;
  /** Raw MRI response, when the active modality is MRI, for its label set. */
  mriData?: MriPredictResponse | null;
  /**
   * Combined notes only: the X-ray and MRI studies. The backend derives the
   * grade, confidence and labels from these.
   */
  studies?: StudyResult[];
  /** Panel heading. */
  title?: string;
  /** Name recorded against the sign-off. */
  clinicianName?: string;
};

export function ClinicalNoteSection({
  patient,
  modality,
  grade,
  confidence,
  mriData,
  studies,
  title,
  clinicianName = "Dr. KneeXpert",
}: Props) {
  const { signOffClinicalNote } = usePatients();

  const request = useMemo<ClinicalNoteRequest>(() => {
    const positive =
      modality === "mri"
        ? (mriData?.multilabel_predictions ?? [])
            .filter(label => label.predicted)
            .map(label => ({ name: label.name, probability: label.probability }))
        : [];
    return {
      modality,
      grade,
      confidence,
      positive_labels: positive,
      ...(modality === "combined" ? { studies } : {}),
      // Patient context lives in browser storage, so the backend has no access
      // to it and it must travel in the request body.
      patient_context: {
        age: patient.age,
        gender: patient.gender,
        bmi: patient.bmi,
        pain_level: patient.painLevel,
        history: patient.history,
        symptoms: patient.symptoms,
      },
    };
  }, [
    modality,
    grade,
    confidence,
    mriData,
    studies,
    patient.age,
    patient.gender,
    patient.bmi,
    patient.painLevel,
    patient.history,
    patient.symptoms,
  ]);

  const query = useClinicalNote(patient.id, request);
  const response = query.data ?? null;

  const [llmCfg, setLlmCfg] = useState<LlmConfigResponse | null>(null);
  const [installState, setInstallState] = useState<LlmInstallState | null>(null);

  useEffect(() => {
    let active = true;
    void fetchLlmConfig().then(cfg => {
      if (!active || !cfg) return;
      setLlmCfg(cfg);
      if (cfg.setup) setInstallState(cfg.setup);
    });
    return () => {
      active = false;
    };
  }, []);

  const isInstalling = Boolean(installState?.running);
  useEffect(() => {
    if (!isInstalling) return;
    const timer = window.setInterval(async () => {
      const st = await fetchLocalLlmInstallStatus();
      if (!st) return;
      setInstallState(st.setup);
      if (!st.setup.running) {
        const refreshed = await fetchLlmConfig();
        if (refreshed) setLlmCfg(refreshed);
        if (st.setup.ready) {
          toast.success("Local Meditron3-8B is ready", {
            description: "Generating clinical note now...",
          });
          void query.refetch();
        } else if (st.setup.error) {
          toast.error("Local Meditron setup failed", { description: st.setup.error });
        }
      }
    }, 2000);
    return () => window.clearInterval(timer);
  }, [isInstalling, query]);

  const handleInstallLocal = async () => {
    try {
      const res = await triggerLocalLlmInstall();
      setInstallState(res.setup);
      toast.info("Setting up local Meditron3-8B (free)", {
        description: res.setup.message,
      });
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Could not start local Meditron setup");
    }
  };

  const llmReady = Boolean(llmCfg?.available && llmCfg?.model_present);

  const viewState: ClinicalNoteViewState =
    query.isPending || query.isFetching
      ? { kind: "loading" }
      : query.isError
        ? { kind: "error", error: query.error }
        : query.data
          ? { kind: "ready", response: query.data }
          : { kind: "loading" };

  // Stamped when the note arrives, so sign-off does not overwrite it.
  const generatedAt = useMemo(
    () => (query.data ? new Date().toISOString() : null),
    [query.data],
  );

  const existing = useMemo(
    () => patient.report?.clinicalNotes?.find(note => note.modality === modality),
    [patient.report?.clinicalNotes, modality],
  );

  const record = useCallback(
    (status: SignedClinicalNote["status"], extra: Partial<SignedClinicalNote>) => {
      const note = response?.clinical_note;
      if (!note) return;
      signOffClinicalNote(patient.id, {
        noteId: `${patient.id}-${modality}-${Date.now()}`,
        modality,
        generatedText: note.synthesis,
        nextSteps: note.next_steps,
        status,
        groundingScore: response?.grounding_score ?? null,
        gateAttempts: response?.gate_attempts ?? 0,
        fallbackReason: response?.fallback_reason ?? null,
        generatedBy: response?.generated_by ?? null,
        citations: (response?.retrieved_passages ?? []).map(passage => ({
          passageId: passage.passage_id,
          source: passage.source,
          url: passage.url ?? null,
        })),
        // When the model produced it, not when it was signed off: conflating
        // the two would misreport how old the advice is.
        generatedAt: generatedAt ?? new Date().toISOString(),
        reviewedBy: clinicianName,
        reviewedAt: new Date().toISOString(),
        ...extra,
      });
    },
    [response, generatedAt, patient.id, modality, signOffClinicalNote, clinicianName],
  );

  return (
    <div className="space-y-2.5">
      {llmCfg && (
        <div
          className={`rounded-lg border px-3 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs ${
            llmReady
              ? "bg-success/5 border-success/20"
              : "bg-warning/5 border-warning/30"
          }`}
        >
          <div className="flex items-center gap-2 min-w-0">
            {isInstalling ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin text-primary flex-shrink-0" />
            ) : llmReady ? (
              <CheckCircle2 className="w-3.5 h-3.5 text-success flex-shrink-0" />
            ) : (
              <AlertTriangle className="w-3.5 h-3.5 text-warning flex-shrink-0" />
            )}
            <div className="min-w-0">
              <span className="font-medium text-foreground">
                Clinical Note AI:{" "}
                {isInstalling
                  ? installState?.message || "Setting up Local Meditron3-8B..."
                  : llmReady
                    ? llmCfg.active_provider === "huggingface"
                      ? "Hugging Face Ready"
                      : "Local Meditron3-8B Ready (Free)"
                    : "Local Meditron3-8B Not Ready"}
              </span>
              {!llmReady && !isInstalling && (
                <p className="text-[11px] text-muted-foreground mt-0.5">
                  {installState?.error ?? llmCfg.error ?? "Start or install free local Ollama + Meditron3-8B to generate clinical notes."}
                </p>
              )}
            </div>
          </div>

          {!llmReady && (
            <div className="flex items-center gap-1.5 flex-shrink-0">
              <button
                disabled={isInstalling}
                onClick={() => void handleInstallLocal()}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-primary text-primary-foreground text-[11px] font-medium hover:bg-primary/90 disabled:opacity-50"
              >
                {isInstalling ? <Loader2 className="w-3 h-3 animate-spin" /> : <Download className="w-3 h-3" />}
                {isInstalling ? "Setting up..." : "Start / Install Local Meditron"}
              </button>
              <a
                href="/settings"
                className="inline-flex items-center gap-1 px-2 py-1 rounded-md border bg-background text-[11px] font-medium hover:bg-muted"
              >
                <Settings className="w-3 h-3" />Settings
              </a>
            </div>
          )}
        </div>
      )}

      <ClinicalNotePanel
        title={title}
        state={viewState}
        status={existing?.status ?? null}
        reviewedText={existing?.reviewedText}
        onAccept={() => {
          record("accepted", {});
          toast.success("Clinical note signed off", {
            description: "It will appear in the exported report.",
          });
        }}
        onEdit={text => {
          record("edited", { reviewedText: text });
          toast.success("Edited note signed off", {
            description: "The model's original wording is retained for audit.",
          });
        }}
        onReject={reason => {
          record("rejected", { rejectionReason: reason });
          toast.message("Clinical note rejected", {
            description: "It will not appear in the exported report.",
          });
        }}
        onRegenerate={() => {
          void query.refetch();
          toast.message("Regenerating clinical note…");
        }}
      />
    </div>
  );
}
