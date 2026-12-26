import { useCallback, useEffect, useMemo, useState } from "react";
import { AlertTriangle, CheckCircle2, ExternalLink, Loader2, RefreshCw, Settings } from "lucide-react";
import { toast } from "sonner";

import { ClinicalNotePanel } from "./ClinicalNotePanel";
import type { ClinicalNoteViewState } from "./ClinicalNotePanel";
import { useClinicalNote } from "@/hooks/useClinicalNote";
import { usePatients } from "@/context/PatientContext";
import type { Patient, SignedClinicalNote } from "@/data/patients";
import {
  fetchLlmConfig,
  type ClinicalNoteRequest,
  type LlmConfigResponse,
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
  const [verifying, setVerifying] = useState(false);

  useEffect(() => {
    let active = true;
    void fetchLlmConfig().then(cfg => {
      if (!active || !cfg) return;
      setLlmCfg(cfg);
    });
    return () => {
      active = false;
    };
  }, []);

  const handleVerifyMeditron = async () => {
    setVerifying(true);
    try {
      const cfg = await fetchLlmConfig();
      if (!cfg) {
        toast.error("Could not reach KneeXpert backend to verify Meditron.");
        return;
      }
      setLlmCfg(cfg);
      if (cfg.available && cfg.model_present) {
        toast.success(`Meditron verified (${cfg.active_model ?? "meditron3-8b"})`, {
          description: "Generating clinical note now...",
        });
        void query.refetch();
      } else {
        toast.warning("Meditron not detected yet", {
          description: cfg.error ?? "Ensure Ollama is running and Meditron3-8B is installed.",
        });
      }
    } finally {
      setVerifying(false);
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
          className={`rounded-lg border px-3 py-2.5 space-y-2 text-xs ${
            llmReady
              ? "bg-success/5 border-success/20"
              : "bg-warning/5 border-warning/30"
          }`}
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 min-w-0">
              {verifying ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin text-primary flex-shrink-0" />
              ) : llmReady ? (
                <CheckCircle2 className="w-3.5 h-3.5 text-success flex-shrink-0" />
              ) : (
                <AlertTriangle className="w-3.5 h-3.5 text-warning flex-shrink-0" />
              )}
              <div className="min-w-0">
                <span className="font-medium text-foreground">
                  Clinical Note AI:{" "}
                  {llmReady
                    ? llmCfg.active_provider === "huggingface"
                      ? `Hugging Face Ready (${llmCfg.active_model ?? llmCfg.hf_llm_model})`
                      : `Meditron Ready (${llmCfg.active_model ?? "meditron3-8b"})`
                    : "Meditron Not Detected"}
                </span>
                {!llmReady && (
                  <p className="text-[11px] text-muted-foreground mt-0.5">
                    {llmCfg.error ?? "Install Ollama and Meditron3-8B locally, then click Verify Meditron."}
                  </p>
                )}
              </div>
            </div>

            {!llmReady && (
              <div className="flex items-center gap-1.5 flex-shrink-0">
                <button
                  disabled={verifying}
                  onClick={() => void handleVerifyMeditron()}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-primary text-primary-foreground text-[11px] font-medium hover:bg-primary/90 disabled:opacity-50"
                >
                  {verifying ? <Loader2 className="w-3 h-3 animate-spin" /> : <RefreshCw className="w-3 h-3" />}
                  {verifying ? "Verifying..." : "Verify Meditron"}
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

          {!llmReady && llmCfg.llm_provider !== "huggingface" && (
            <div className="rounded-md bg-background/80 border p-2.5 space-y-1.5 text-[11px] text-muted-foreground">
              <p className="font-medium text-foreground">How to install Meditron3-8B (free &amp; local):</p>
              <ol className="list-decimal list-inside space-y-1">
                <li>
                  Install and open{" "}
                  <a href="https://ollama.com/download" target="_blank" rel="noreferrer" className="text-primary underline inline-flex items-center gap-0.5">
                    Ollama <ExternalLink className="w-2.5 h-2.5" />
                  </a>
                </li>
                <li>
                  Pull{" "}
                  <a href="https://huggingface.co/mradermacher/Meditron3-8B-GGUF" target="_blank" rel="noreferrer" className="text-primary underline inline-flex items-center gap-0.5">
                    Meditron3-8B GGUF <ExternalLink className="w-2.5 h-2.5" />
                  </a>{" "}
                  and register the template in a terminal:
                  <pre className="mt-1 p-1.5 rounded bg-muted text-[10px] text-foreground overflow-x-auto">
{`ollama pull hf.co/mradermacher/Meditron3-8B-GGUF:Q4_K_M
ollama create meditron3-8b -f backend/rag/Modelfile.meditron3`}
                  </pre>
                </li>
                <li>Click <span className="font-medium text-foreground">Verify Meditron</span> above.</li>
              </ol>
            </div>
          )}
        </div>
      )}

      <ClinicalNotePanel
        title={title}
        state={viewState}
        status={existing?.status ?? null}
        reviewedText={existing?.reviewedText}
        savedNextSteps={existing?.nextSteps}
        isManualNote={existing?.generatedBy === "manual"}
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
        onManualSave={(text, nextSteps) => {
          const now = new Date().toISOString();
          signOffClinicalNote(patient.id, {
            noteId: `${patient.id}-${modality}-${Date.now()}`,
            modality,
            generatedText: text,
            reviewedText: text,
            nextSteps,
            status: "edited",
            groundingScore: null,
            gateAttempts: 0,
            fallbackReason: response?.fallback_reason ?? "llm_unavailable",
            generatedBy: "manual",
            citations: [],
            generatedAt: now,
            reviewedBy: clinicianName,
            reviewedAt: now,
          });
          toast.success("Manual clinical feedback saved", {
            description: "It will appear in the patient report and PDF export.",
          });
        }}
      />
    </div>
  );
}
