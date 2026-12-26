import { useCallback, useEffect, useState } from "react";
import { motion } from "framer-motion";
import { useTheme } from "@/components/ThemeProvider";
import {
  Bell, Shield, Monitor, Palette, Cpu, RefreshCw, Cloud, Download, Loader2, CheckCircle2,
  ToggleLeft, ToggleRight, Check, Lock, HardDrive, Trash2, BookOpen
} from "lucide-react";
import { resetTutorial } from "@/components/TutorialOverlay";
import { usePatients } from "@/context/PatientContext";
import { getAppMode } from "@/lib/appMode";
import {
  fetchBackboneHealth,
  fetchLlmConfig,
  fetchModelConfig,
  fetchModelDownloadStatus,
  triggerLocalModelDownload,
  updateLlmConfig,
  updateModelConfig,
  type BackboneHealth,
  type LlmConfigResponse,
  type LlmProviderMode,
  type ModelConfigResponse,
  type ModelSourceMode,
} from "@/lib/diagnosticApi";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { toast } from "sonner";

const containerVariants = {
  hidden: { opacity: 0, y: 8 },
  visible: { opacity: 1, y: 0, transition: { duration: 0.3, ease: [0.25, 0.1, 0.25, 1] as const, staggerChildren: 0.05 } },
};
const itemVariants = {
  hidden: { opacity: 0, y: 4 },
  visible: { opacity: 1, y: 0 },
};

type SettingsTab = "notifications" | "appearance" | "security" | "system";

const tabs: { id: SettingsTab; label: string; icon: any }[] = [
  { id: "notifications", label: "Notifications", icon: Bell },
  { id: "appearance", label: "Appearance", icon: Palette },
  { id: "security", label: "Security & Privacy", icon: Shield },
  { id: "system", label: "System", icon: Monitor },
];

export default function SettingsPage() {
  const [activeTab, setActiveTab] = useState<SettingsTab>("notifications");
  const { theme, setTheme } = useTheme();
  const { patients } = usePatients();
  const appMode = getAppMode();
  const isDesktop = appMode === "desktop";


  // Notifications

  // Notifications
  const [notifyNewScan, setNotifyNewScan] = useState(true);
  const [notifyFlagged, setNotifyFlagged] = useState(true);
  const [notifyTraining, setNotifyTraining] = useState(false);
  const [notifyReport, setNotifyReport] = useState(true);

  // Appearance
  const [compactMode, setCompactMode] = useState(false);
  const [showConfidence, setShowConfidence] = useState(true);

  // System / live AI models
  const [health, setHealth] = useState<BackboneHealth | null>(null);
  const [modelCfg, setModelCfg] = useState<ModelConfigResponse | null>(null);
  const [llmCfg, setLlmCfg] = useState<LlmConfigResponse | null>(null);
  const [verifyingLlm, setVerifyingLlm] = useState(false);
  const [hfModelInput, setHfModelInput] = useState("");
  const [hfTokenInput, setHfTokenInput] = useState("");
  const [savingLlm, setSavingLlm] = useState(false);
  const [loadingModels, setLoadingModels] = useState(false);
  const [switchingSource, setSwitchingSource] = useState(false);
  const [showModelsDialog, setShowModelsDialog] = useState(false);
  const [selectedToDownload, setSelectedToDownload] = useState<Set<string>>(new Set());

  const loadModels = useCallback(async () => {
    setLoadingModels(true);
    try {
      const [h, cfg, llm] = await Promise.all([
        fetchBackboneHealth(),
        fetchModelConfig(),
        fetchLlmConfig(),
      ]);
      setHealth(h);
      setModelCfg(cfg);
      setLlmCfg(llm);
      if (llm?.hf_llm_model) setHfModelInput(llm.hf_llm_model);
    } finally {
      setLoadingModels(false);
    }
  }, []);

  const handleSaveLlm = async (nextProvider?: LlmProviderMode) => {
    setSavingLlm(true);
    try {
      const payload: { llm_provider?: LlmProviderMode; hf_llm_model?: string; hf_token?: string } = {};
      if (nextProvider) payload.llm_provider = nextProvider;
      if (hfModelInput.trim()) payload.hf_llm_model = hfModelInput.trim();
      if (hfTokenInput.trim()) payload.hf_token = hfTokenInput.trim();
      const updated = await updateLlmConfig(payload);
      setLlmCfg(updated);
      setHfTokenInput("");
      setHealth(await fetchBackboneHealth());
      if (updated.available && updated.model_present) {
        toast.success(`Clinical Note AI ready (${updated.active_model ?? (updated.active_provider === "huggingface" ? "Hugging Face" : "Ollama")})`);
      } else {
        toast.warning("Clinical Note AI updated", {
          description: updated.error ?? "Provider is currently unreachable.",
        });
      }
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Failed to update Clinical Note AI");
    } finally {
      setSavingLlm(false);
    }
  };

  useEffect(() => {
    if (activeTab === "system" && !health && !loadingModels) {
      void loadModels();
    }
  }, [activeTab, health, loadingModels, loadModels]);

  const handleVerifyMeditron = async () => {
    setVerifyingLlm(true);
    try {
      const cfg = await fetchLlmConfig();
      if (!cfg) {
        toast.error("Could not reach KneeXpert backend to verify Meditron.");
        return;
      }
      setLlmCfg(cfg);
      setHealth(await fetchBackboneHealth());
      if (cfg.available && cfg.model_present) {
        toast.success(`Meditron verified (${cfg.active_model ?? "meditron3-8b"})`);
      } else {
        toast.warning("Meditron not detected yet", {
          description: cfg.error ?? "Ensure Ollama is running and Meditron3-8B is installed.",
        });
      }
    } finally {
      setVerifyingLlm(false);
    }
  };

  // Poll download progress while checkpoints are downloading to local disk
  const isDownloading = Boolean(modelCfg?.download.running);
  useEffect(() => {
    if (!isDownloading) return;
    const timer = window.setInterval(async () => {
      const st = await fetchModelDownloadStatus();
      if (!st) return;
      setModelCfg(prev => (prev ? { ...prev, download: st.download, inventory: st.inventory } : prev));
      if (!st.download.running) {
        if (st.download.failed.length > 0) {
          toast.error(`Model install finished with ${st.download.failed.length} error(s).`, {
            description: st.download.failed[0]?.file,
          });
        } else {
          toast.success(`Installed ${st.download.downloaded.length} model(s) locally`, {
            description: `${st.inventory.downloaded}/${st.inventory.total} checkpoints now stored on disk.`,
          });
        }
        setSelectedToDownload(new Set());
        void loadModels();
      }
    }, 1500);
    return () => window.clearInterval(timer);
  }, [isDownloading, loadModels]);

  const handleSelectModelSource = async (mode: ModelSourceMode) => {
    if (!isDesktop) return;
    setSwitchingSource(true);
    try {
      const updated = await updateModelConfig(mode, false);
      setModelCfg(updated);
      setHealth(await fetchBackboneHealth());
      if (mode === "local") {
        if (updated.inventory.downloaded === 0) {
          toast.warning("Switched to Local Models (0 installed)", {
            description: "Select models to download below so predictions can run locally.",
          });
          setShowModelsDialog(true);
        } else if (!updated.inventory.all_downloaded) {
          toast.info(`Switched to Local Models (${updated.inventory.downloaded}/${updated.inventory.total} installed)`, {
            description: "You can download additional checkpoints anytime in Available Models.",
          });
        } else {
          toast.success("Switched to Local Models", {
            description: "All 15 checkpoints are already installed locally.",
          });
        }
      } else {
        toast.success("Switched to Hugging Face models", {
          description: "Checkpoints load on demand from qchau/kneexpert-models.",
        });
      }
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Failed to switch model source");
    } finally {
      setSwitchingSource(false);
    }
  };

  const handleDownloadModels = async (filenames?: string[]) => {
    if (!isDesktop) return;
    try {
      const res = await triggerLocalModelDownload(filenames);
      setModelCfg(prev => (prev ? { ...prev, download: res.download, inventory: res.inventory } : prev));
      if (res.download.total === 0) {
        toast.info("Selected models are already downloaded locally.");
      } else {
        toast.info(`Installing ${res.download.total} model(s) locally...`, {
          description: `Starting with ${res.download.current_file ?? "first checkpoint"}`,
        });
      }
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Failed to start download");
    }
  };

  const toggleModelSelection = (filename: string) => {
    setSelectedToDownload(prev => {
      const next = new Set(prev);
      if (next.has(filename)) next.delete(filename);
      else next.add(filename);
      return next;
    });
  };

  const activeSource: ModelSourceMode = isDesktop
    ? (modelCfg?.model_source ?? (health?.model_source as ModelSourceMode | undefined) ?? "huggingface")
    : "huggingface";
  const inventoryItems = modelCfg?.inventory.items ?? [];
  const inventoryByFile = new Map(inventoryItems.map(i => [i.filename, i]));
  const missingFiles = inventoryItems.filter(i => !i.downloaded).map(i => i.filename);
  const localDownloaded = modelCfg?.inventory.downloaded ?? 0;
  const localTotal = modelCfg?.inventory.total ?? 15;
  const downloadPct = modelCfg?.download.total
    ? Math.round((modelCfg.download.completed / modelCfg.download.total) * 100)
    : 0;

  const xrayCatalog = health?.model_catalog ?? [];
  const mriModels = [
    {
      id: "macs_net",
      name: "MACS-Net (Swin-UNETR)",
      role: "2D MRI artifact removal",
      ready: Boolean(health?.mri_models_available?.macs_net),
    },
    {
      id: "deit_small",
      name: "DeiT-Small (2.5D Multi-Label)",
      role: "SKM-TEA pathology classification",
      ready: Boolean(health?.mri_models_available?.deit_small),
    },
  ];
  const readyMriCount = mriModels.filter(m => m.ready).length;

  const Toggle = ({ value, onChange }: { value: boolean; onChange: (v: boolean) => void }) => (
    <button onClick={() => onChange(!value)} className="flex-shrink-0">
      {value ? <ToggleRight className="w-8 h-8 text-primary" /> : <ToggleLeft className="w-8 h-8 text-muted-foreground" />}
    </button>
  );

  return (
    <div className="min-h-screen overflow-auto">
      <motion.div variants={containerVariants} initial="hidden" animate="visible" className="p-4 sm:p-6">
        <motion.div variants={itemVariants} className="mb-6">
          <h1 className="text-xl sm:text-2xl font-semibold tracking-tight">Settings</h1>
          <p className="text-xs sm:text-sm text-muted-foreground mt-0.5">Personal preferences and application settings</p>
        </motion.div>

        <motion.div variants={itemVariants} className="flex flex-col sm:flex-row gap-6">
          {/* Sidebar */}
          <div className="sm:w-48 flex-shrink-0">
            <div className="flex sm:flex-col gap-1 overflow-x-auto sm:overflow-visible pb-2 sm:pb-0">
              {tabs.map(tab => (
                <button
                  key={tab.id}
                  onClick={() => setActiveTab(tab.id)}
                  className={`flex items-center gap-2.5 px-3 py-2 rounded-lg text-sm transition-all whitespace-nowrap ${
                    activeTab === tab.id
                      ? "bg-primary text-primary-foreground font-medium"
                      : "text-muted-foreground hover:text-foreground hover:bg-muted"
                  }`}
                >
                  <tab.icon className="w-4 h-4 flex-shrink-0" />
                  {tab.label}
                </button>
              ))}
            </div>
          </div>

          {/* Content */}
          <div className="flex-1 min-w-0 space-y-6">
            {/* Notifications */}
            {activeTab === "notifications" && (
              <div className="card-clinical">
                <p className="text-sm font-medium mb-4">Notification Preferences</p>
                <div className="space-y-3">
                  {[
                    { label: "New Scan Uploaded", desc: "Notify when a new scan is uploaded", value: notifyNewScan, set: setNotifyNewScan },
                    { label: "Flagged Cases", desc: "Alert when AI flags a case for review", value: notifyFlagged, set: setNotifyFlagged },
                    { label: "Training Completed", desc: "Notify when model retraining completes", value: notifyTraining, set: setNotifyTraining },
                    { label: "Report Generated", desc: "Notify when a report is auto-generated", value: notifyReport, set: setNotifyReport },
                  ].map(n => (
                    <div key={n.label} className="flex items-center justify-between p-3 rounded-lg border">
                      <div>
                        <p className="text-sm font-medium">{n.label}</p>
                        <p className="text-xs text-muted-foreground mt-0.5">{n.desc}</p>
                      </div>
                      <Toggle value={n.value} onChange={n.set} />
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Appearance */}
            {activeTab === "appearance" && (
              <div className="card-clinical">
                <p className="text-sm font-medium mb-4">Appearance & Display</p>
                <div className="space-y-3">
                  <div className="p-3 rounded-lg border">
                    <p className="text-sm font-medium mb-2">Theme</p>
                    <div className="flex gap-2">
                      {(["light", "dark", "system"] as const).map(t => (
                        <button
                          key={t}
                          onClick={() => setTheme(t)}
                          className={`px-4 py-2 rounded-lg text-sm font-medium capitalize border transition-all ${
                            theme === t ? "bg-primary text-primary-foreground border-primary" : "hover:bg-muted"
                          }`}
                        >{t}</button>
                      ))}
                    </div>
                  </div>
                  <div className="flex items-center justify-between p-3 rounded-lg border">
                    <div><p className="text-sm font-medium">Compact Mode</p><p className="text-xs text-muted-foreground mt-0.5">Reduce spacing for more content density</p></div>
                    <Toggle value={compactMode} onChange={setCompactMode} />
                  </div>
                  <div className="flex items-center justify-between p-3 rounded-lg border">
                    <div><p className="text-sm font-medium">Show Confidence Scores</p><p className="text-xs text-muted-foreground mt-0.5">Display AI confidence in patient lists</p></div>
                    <Toggle value={showConfidence} onChange={setShowConfidence} />
                  </div>
                </div>
              </div>
            )}

            {/* Security */}
            {activeTab === "security" && (
              <div className="card-clinical">
                <p className="text-sm font-medium mb-4">Security & Privacy</p>
                <div className="space-y-3">
                  {[
                    { icon: Lock, title: "Data Encryption", desc: "AES-256 at rest, TLS 1.3 in transit" },
                    { icon: Shield, title: "HIPAA Compliance", desc: "Protected health information handling" },
                  ].map(item => (
                    <div key={item.title} className="p-3 rounded-lg border">
                      <div className="flex items-center gap-2 mb-1">
                        <item.icon className="w-4 h-4 text-muted-foreground" />
                        <p className="text-sm font-medium">{item.title}</p>
                      </div>
                      <p className="text-xs text-muted-foreground">{item.desc}</p>
                      <div className="flex items-center gap-1.5 mt-2">
                        <Check className="w-3.5 h-3.5 text-success" />
                        <span className="text-xs text-success font-medium">Active</span>
                      </div>
                    </div>
                  ))}
                  <div className="p-3 rounded-lg border">
                    <p className="text-sm font-medium mb-1">Training Data Anonymization</p>
                    <p className="text-xs text-muted-foreground">Patient identifiers stripped before training</p>
                    <div className="flex items-center gap-1.5 mt-2">
                      <Check className="w-3.5 h-3.5 text-success" />
                      <span className="text-xs text-success font-medium">Enabled</span>
                    </div>
                  </div>
                  <div className="p-3 rounded-lg border">
                    <p className="text-sm font-medium mb-1">Session Timeout</p>
                    <p className="text-xs text-muted-foreground">Automatically log out after inactivity</p>
                    <select defaultValue="30" className="mt-2 w-full px-3 py-2 rounded-lg border bg-background text-sm focus:outline-none focus:ring-2 focus:ring-ring/20">
                      <option value="15">15 minutes</option>
                      <option value="30">30 minutes</option>
                      <option value="60">1 hour</option>
                      <option value="120">2 hours</option>
                    </select>
                  </div>
                </div>
              </div>
            )}

            {/* System */}
            {activeTab === "system" && (
              <div className="card-clinical">
                <p className="text-sm font-medium mb-4">System Information</p>
                <div className="space-y-3">
                  <div className="flex items-center justify-between p-3 rounded-lg border">
                    <p className="text-sm text-muted-foreground">App Version</p>
                    <p className="text-sm font-medium">KneeXpert v1.4.0</p>
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-2 p-3 rounded-lg border">
                    <div>
                      <p className="text-sm text-muted-foreground">AI Engine</p>
                      <p className="text-xs text-muted-foreground mt-0.5">
                        {loadingModels
                          ? "Checking available models..."
                          : health
                            ? `${xrayCatalog.length} X-Ray · ${readyMriCount}/${mriModels.length} MRI models (${activeSource})`
                            : "Backend offline — start API to inspect models"}
                      </p>
                    </div>
                    <button
                      onClick={() => {
                        setShowModelsDialog(true);
                        void loadModels();
                      }}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs font-medium hover:bg-muted transition-colors"
                    >
                      <Cpu className="w-3.5 h-3.5" />View Available Models
                    </button>
                  </div>

                  {/* Model Storage Source (Desktop: switch HF vs Local + auto-download; Web: persistent HF) */}
                  <div className="p-3 rounded-lg border space-y-2.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <p className="text-sm font-medium">Model Storage</p>
                        <p className="text-xs text-muted-foreground mt-0.5">
                          {isDesktop
                            ? `Desktop mode · ${localDownloaded}/${localTotal} checkpoints stored locally`
                            : "Web mode uses Hugging Face models persistently"}
                        </p>
                      </div>
                      {isDesktop ? (
                        <div className="flex items-center gap-1 bg-muted p-0.5 rounded-lg">
                          <button
                            disabled={switchingSource || !health}
                            onClick={() => void handleSelectModelSource("huggingface")}
                            className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs font-medium transition-colors disabled:opacity-50 ${
                              activeSource !== "local"
                                ? "bg-background text-foreground shadow-sm"
                                : "text-muted-foreground hover:text-foreground"
                            }`}
                          >
                            <Cloud className="w-3.5 h-3.5" />Hugging Face
                          </button>
                          <button
                            disabled={switchingSource || !health}
                            onClick={() => void handleSelectModelSource("local")}
                            className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs font-medium transition-colors disabled:opacity-50 ${
                              activeSource === "local"
                                ? "bg-background text-foreground shadow-sm"
                                : "text-muted-foreground hover:text-foreground"
                            }`}
                          >
                            <Download className="w-3.5 h-3.5" />Local Models
                          </button>
                        </div>
                      ) : (
                        <span className="inline-flex items-center gap-1.5 text-xs font-medium px-2.5 py-1 rounded-full bg-primary/10 text-primary">
                          <Cloud className="w-3.5 h-3.5" />Hugging Face (Persistent)
                        </span>
                      )}
                    </div>

                    {isDesktop && modelCfg?.download.running && (
                      <div className="space-y-1.5 pt-1">
                        <div className="flex items-center justify-between text-xs">
                          <span className="inline-flex items-center gap-1.5 text-muted-foreground truncate">
                            <Loader2 className="w-3 h-3 animate-spin text-primary flex-shrink-0" />
                            Installing {modelCfg.download.current_file ?? "..."}
                          </span>
                          <span className="font-medium flex-shrink-0 ml-2">
                            {modelCfg.download.completed}/{modelCfg.download.total} ({downloadPct}%)
                          </span>
                        </div>
                        <div className="w-full h-1.5 rounded-full bg-muted overflow-hidden">
                          <div
                            className="h-full bg-primary transition-all"
                            style={{ width: `${downloadPct}%` }}
                          />
                        </div>
                      </div>
                    )}
                  </div>

                  {/* Clinical Note AI (LLM): Ollama local Meditron3-8B vs Hugging Face */}
                  <div className="p-3 rounded-lg border space-y-2.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <div className="flex items-center gap-2">
                          <p className="text-sm font-medium">Clinical Note AI (Meditron / LLM)</p>
                          {llmCfg && (
                            <span
                              className={`text-[10px] font-medium px-2 py-0.5 rounded-full ${
                                llmCfg.available && llmCfg.model_present
                                  ? "bg-success/10 text-success"
                                  : "bg-warning/10 text-warning"
                              }`}
                            >
                              {llmCfg.available && llmCfg.model_present
                                ? llmCfg.active_provider === "huggingface"
                                  ? `Hugging Face Ready (${llmCfg.active_model ?? llmCfg.hf_llm_model})`
                                  : `Meditron Ready (${llmCfg.active_model ?? "meditron3-8b"})`
                                : "Not Detected"}
                            </span>
                          )}
                        </div>
                        <p className="text-xs text-muted-foreground mt-0.5">
                          Install local Ollama + Meditron3-8B (free &amp; offline) or use Hugging Face Inference.
                        </p>
                      </div>
                      <div className="flex items-center gap-1 bg-muted p-0.5 rounded-lg">
                        {(
                          [
                            { id: "ollama", label: "Local Meditron (Free)" },
                            { id: "auto", label: "Auto" },
                            { id: "huggingface", label: "Hugging Face" },
                          ] as const
                        ).map(opt => (
                          <button
                            key={opt.id}
                            disabled={savingLlm || !health}
                            onClick={() => void handleSaveLlm(opt.id)}
                            className={`px-2.5 py-1.5 rounded-md text-xs font-medium transition-colors disabled:opacity-50 ${
                              (llmCfg?.llm_provider ?? "ollama") === opt.id
                                ? "bg-background text-foreground shadow-sm"
                                : "text-muted-foreground hover:text-foreground"
                            }`}
                          >
                            {opt.label}
                          </button>
                        ))}
                      </div>
                    </div>

                    {(llmCfg?.llm_provider ?? "ollama") !== "huggingface" && (
                      <div className="rounded-md bg-muted/40 border p-2.5 space-y-2 text-xs">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="text-muted-foreground">
                            {llmCfg?.available && llmCfg?.model_present
                              ? `Connected to Ollama · active model: ${llmCfg.active_model ?? "meditron3-8b"}`
                              : (llmCfg?.error ?? "Install Ollama and Meditron3-8B, then click Verify Meditron.")}
                          </span>
                          <button
                            disabled={verifyingLlm || !health}
                            onClick={() => void handleVerifyMeditron()}
                            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-primary text-primary-foreground text-xs font-medium hover:bg-primary/90 disabled:opacity-50"
                          >
                            {verifyingLlm ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <RefreshCw className="w-3.5 h-3.5" />}
                            {verifyingLlm ? "Verifying..." : "Verify Meditron"}
                          </button>
                        </div>
                        {!(llmCfg?.available && llmCfg?.model_present) && (
                          <ol className="list-decimal list-inside space-y-1 text-[11px] text-muted-foreground">
                            <li>
                              Download and open{" "}
                              <a href="https://ollama.com/download" target="_blank" rel="noreferrer" className="text-primary underline">
                                Ollama (ollama.com/download)
                              </a>
                            </li>
                            <li>
                              Install{" "}
                              <a href="https://huggingface.co/mradermacher/Meditron3-8B-GGUF" target="_blank" rel="noreferrer" className="text-primary underline">
                                Meditron3-8B GGUF
                              </a>{" "}
                              from terminal:
                              <pre className="mt-1 p-1.5 rounded bg-background border text-[10px] text-foreground overflow-x-auto">
{`ollama pull hf.co/mradermacher/Meditron3-8B-GGUF:Q4_K_M
ollama create meditron3-8b -f backend/rag/Modelfile.meditron3`}
                              </pre>
                            </li>
                            <li>Click <span className="font-medium text-foreground">Verify Meditron</span> to confirm detection.</li>
                          </ol>
                        )}
                      </div>
                    )}

                    {(llmCfg?.llm_provider === "huggingface" || llmCfg?.llm_provider === "auto") && (
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 pt-1">
                        <input
                          value={hfModelInput}
                          onChange={e => setHfModelInput(e.target.value)}
                          placeholder="HF model (e.g. meta-llama/Llama-3.1-8B-Instruct)"
                          className="px-3 py-1.5 rounded-md border bg-background text-xs focus:outline-none focus:ring-2 focus:ring-ring/20"
                        />
                        <div className="flex gap-1.5">
                          <input
                            type="password"
                            value={hfTokenInput}
                            onChange={e => setHfTokenInput(e.target.value)}
                            placeholder={llmCfg?.hf_token_configured ? "HF token saved (enter to replace)" : "Paste Hugging Face token (hf_...)"}
                            className="flex-1 min-w-0 px-3 py-1.5 rounded-md border bg-background text-xs focus:outline-none focus:ring-2 focus:ring-ring/20"
                          />
                          <button
                            disabled={savingLlm || !health}
                            onClick={() => void handleSaveLlm()}
                            className="px-3 py-1.5 rounded-md bg-primary text-primary-foreground text-xs font-medium hover:bg-primary/90 disabled:opacity-50"
                          >
                            Save
                          </button>
                        </div>
                      </div>
                    )}
                    {llmCfg?.error && (
                      <p className="text-[11px] text-warning">{llmCfg.error}</p>
                    )}
                  </div>

                  {[
                    { label: "Runtime Mode", value: isDesktop ? "Desktop App" : "Web Browser" },
                    { label: "Database", value: `SQLite (local) · ${patients.length} patients` },
                    { label: "API Status", value: health?.status === "healthy" ? "Operational" : loadingModels ? "Checking..." : "Offline" },
                  ].map(item => (
                    <div key={item.label} className="flex items-center justify-between p-3 rounded-lg border">
                      <p className="text-sm text-muted-foreground">{item.label}</p>
                      <p className="text-sm font-medium">{item.value}</p>
                    </div>
                  ))}
                </div>
                <div className="flex gap-2 mt-4 flex-wrap">
                  <button
                    onClick={() => { resetTutorial(); toast.success("Tutorial reset! Refresh the page to see it."); }}
                    className="flex items-center gap-2 px-4 py-2 rounded-lg border text-sm font-medium hover:bg-muted transition-colors"
                  >
                    <BookOpen className="w-4 h-4" />Restart Tutorial
                  </button>
                  <button className="flex items-center gap-2 px-4 py-2 rounded-lg border text-sm font-medium hover:bg-muted transition-colors">
                    <HardDrive className="w-4 h-4" />Clear Cache
                  </button>
                  <button className="flex items-center gap-2 px-4 py-2 rounded-lg border text-sm font-medium text-destructive hover:bg-destructive/10 transition-colors">
                    <Trash2 className="w-4 h-4" />Reset Settings
                  </button>
                </div>
              </div>
            )}
          </div>
        </motion.div>
      </motion.div>

      <Dialog open={showModelsDialog} onOpenChange={setShowModelsDialog}>
        <DialogContent className="max-w-2xl max-h-[85vh] flex flex-col">
          <DialogHeader>
            <div className="flex items-center justify-between gap-2 pr-6">
              <div>
                <DialogTitle>Available AI Models</DialogTitle>
                <DialogDescription>
                  {health
                    ? `Active source: ${activeSource} · ${localDownloaded}/${localTotal} installed locally${health.hf_model_repo ? ` · ${health.hf_model_repo}` : ""}`
                    : "Unable to reach backend API"}
                </DialogDescription>
              </div>
              <button
                onClick={() => void loadModels()}
                disabled={loadingModels}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md border text-xs font-medium hover:bg-muted disabled:opacity-50"
              >
                <RefreshCw className={`w-3.5 h-3.5 ${loadingModels ? "animate-spin" : ""}`} />Refresh
              </button>
            </div>
          </DialogHeader>

          {/* Desktop selective download toolbar + live installing progress */}
          {isDesktop && health && (
            <div className="rounded-lg border bg-muted/30 p-3 space-y-2.5 flex-shrink-0">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <button
                    disabled={isDownloading || missingFiles.length === 0}
                    onClick={() => setSelectedToDownload(new Set(missingFiles))}
                    className="px-2.5 py-1 rounded-md border bg-background text-xs font-medium hover:bg-muted disabled:opacity-40"
                  >
                    Select All Missing ({missingFiles.length})
                  </button>
                  {selectedToDownload.size > 0 && (
                    <button
                      disabled={isDownloading}
                      onClick={() => setSelectedToDownload(new Set())}
                      className="px-2 py-1 rounded-md text-xs text-muted-foreground hover:text-foreground"
                    >
                      Clear
                    </button>
                  )}
                </div>
                <div className="flex items-center gap-2">
                  <button
                    disabled={isDownloading || selectedToDownload.size === 0}
                    onClick={() => void handleDownloadModels(Array.from(selectedToDownload))}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-primary text-primary-foreground text-xs font-medium hover:bg-primary/90 disabled:opacity-40"
                  >
                    {isDownloading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Download className="w-3.5 h-3.5" />}
                    Download Selected ({selectedToDownload.size})
                  </button>
                  <button
                    disabled={isDownloading || missingFiles.length === 0}
                    onClick={() => void handleDownloadModels()}
                    className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md border bg-background text-xs font-medium hover:bg-muted disabled:opacity-40"
                  >
                    Download All
                  </button>
                </div>
              </div>

              {modelCfg?.download.running && (
                <div className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="inline-flex items-center gap-1.5 text-muted-foreground truncate">
                      <Loader2 className="w-3 h-3 animate-spin text-primary flex-shrink-0" />
                      Installing {modelCfg.download.current_file ?? "..."}
                    </span>
                    <span className="font-medium ml-2">
                      {modelCfg.download.completed}/{modelCfg.download.total} ({downloadPct}%)
                    </span>
                  </div>
                  <div className="w-full h-1.5 rounded-full bg-muted overflow-hidden">
                    <div className="h-full bg-primary transition-all" style={{ width: `${downloadPct}%` }} />
                  </div>
                </div>
              )}
            </div>
          )}

          <div className="flex-1 overflow-y-auto space-y-5 pr-1">
            {/* X-Ray Models */}
            <div>
              <div className="flex items-center justify-between mb-2">
                <p className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">X-Ray Models (KL Grading)</p>
                <span className="text-xs text-muted-foreground">
                  {inventoryItems.filter(i => i.subdir === "xray" && i.downloaded).length}/{inventoryItems.filter(i => i.subdir === "xray").length || xrayCatalog.length} local
                </span>
              </div>
              {(inventoryItems.some(i => i.subdir === "xray") || xrayCatalog.length > 0) ? (
                <div className="divide-y rounded-lg border">
                  {(inventoryItems.filter(i => i.subdir === "xray").length > 0
                    ? inventoryItems.filter(i => i.subdir === "xray").map(inv => {
                        const cat = xrayCatalog.find(c => c.weights_file === inv.filename);
                        const isCurr = modelCfg?.download.running && modelCfg.download.current_file === `xray/${inv.filename}`;
                        const checked = selectedToDownload.has(inv.filename);
                        return (
                          <label
                            key={inv.filename}
                            className={`flex items-center justify-between gap-3 px-3 py-2.5 ${isDesktop && !inv.downloaded ? "cursor-pointer hover:bg-muted/40" : ""}`}
                          >
                            <div className="flex items-center gap-2.5 min-w-0">
                              {isDesktop && (
                                <input
                                  type="checkbox"
                                  disabled={inv.downloaded || isDownloading}
                                  checked={inv.downloaded || checked}
                                  onChange={() => toggleModelSelection(inv.filename)}
                                  className="rounded border-input accent-primary"
                                />
                              )}
                              <div className="min-w-0">
                                <p className="text-sm font-medium truncate">{cat?.display_name ?? inv.filename}</p>
                                <p className="text-[11px] text-muted-foreground truncate">
                                  {inv.filename}
                                  {cat?.gmacs ? ` · ${cat.gmacs.toFixed(2)} GMACs` : ""}
                                  {cat?.params_m ? ` · ${cat.params_m.toFixed(1)}M params` : ""}
                                </p>
                              </div>
                            </div>
                            {isCurr ? (
                              <span className="inline-flex items-center gap-1 text-[10px] font-medium px-2 py-0.5 rounded-full bg-primary/10 text-primary flex-shrink-0">
                                <Loader2 className="w-3 h-3 animate-spin" />Installing
                              </span>
                            ) : inv.downloaded ? (
                              <span className="inline-flex items-center gap-1 text-[10px] font-medium px-2 py-0.5 rounded-full bg-success/10 text-success flex-shrink-0">
                                <CheckCircle2 className="w-3 h-3" />Local ({inv.size_mb} MB)
                              </span>
                            ) : (
                              <span className="text-[10px] font-medium px-2 py-0.5 rounded-full bg-muted text-muted-foreground flex-shrink-0">
                                Hugging Face
                              </span>
                            )}
                          </label>
                        );
                      })
                    : xrayCatalog.map(m => (
                        <div key={m.id} className="flex items-center justify-between gap-3 px-3 py-2.5">
                          <div className="min-w-0">
                            <p className="text-sm font-medium truncate">{m.display_name}</p>
                            <p className="text-[11px] text-muted-foreground truncate">{m.family}</p>
                          </div>
                          <span className="text-[10px] font-medium px-2 py-0.5 rounded-full bg-primary/10 text-primary capitalize flex-shrink-0">
                            {m.source ?? "ready"}
                          </span>
                        </div>
                      )))}
                </div>
              ) : (
                <p className="text-xs text-muted-foreground p-3 rounded-lg border">
                  {loadingModels ? "Loading X-ray models..." : "No X-ray models reported. Ensure the backend API is running."}
                </p>
              )}
            </div>

            {/* MRI Models */}
            <div>
              <div className="flex items-center justify-between mb-2">
                <p className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">MRI Pipeline Models</p>
                <span className="text-xs text-muted-foreground">{readyMriCount}/{mriModels.length} ready</span>
              </div>
              <div className="divide-y rounded-lg border">
                {[
                  { id: "macs_net", filename: "best_macs_net.pth", name: "MACS-Net (Swin-UNETR)", role: "2D MRI artifact removal", ready: Boolean(health?.mri_models_available?.macs_net) },
                  { id: "deit_small", filename: "best_deit_small_multilabel_main.pth", name: "DeiT-Small (2.5D Multi-Label)", role: "SKM-TEA pathology classification", ready: Boolean(health?.mri_models_available?.deit_small) },
                ].map(m => {
                  const inv = inventoryByFile.get(m.filename);
                  const downloaded = Boolean(inv?.downloaded);
                  const isCurr = modelCfg?.download.running && modelCfg.download.current_file === `mri/${m.filename}`;
                  const checked = selectedToDownload.has(m.filename);
                  return (
                    <label
                      key={m.id}
                      className={`flex items-center justify-between gap-3 px-3 py-2.5 ${isDesktop && !downloaded ? "cursor-pointer hover:bg-muted/40" : ""}`}
                    >
                      <div className="flex items-center gap-2.5 min-w-0">
                        {isDesktop && (
                          <input
                            type="checkbox"
                            disabled={downloaded || isDownloading}
                            checked={downloaded || checked}
                            onChange={() => toggleModelSelection(m.filename)}
                            className="rounded border-input accent-primary"
                          />
                        )}
                        <div className="min-w-0">
                          <p className="text-sm font-medium">{m.name}</p>
                          <p className="text-[11px] text-muted-foreground">{m.role} · {m.filename}</p>
                        </div>
                      </div>
                      {isCurr ? (
                        <span className="inline-flex items-center gap-1 text-[10px] font-medium px-2 py-0.5 rounded-full bg-primary/10 text-primary flex-shrink-0">
                          <Loader2 className="w-3 h-3 animate-spin" />Installing
                        </span>
                      ) : downloaded ? (
                        <span className="inline-flex items-center gap-1 text-[10px] font-medium px-2 py-0.5 rounded-full bg-success/10 text-success flex-shrink-0">
                          <CheckCircle2 className="w-3 h-3" />Local ({inv?.size_mb} MB)
                        </span>
                      ) : (
                        <span className={`text-[10px] font-medium px-2 py-0.5 rounded-full flex-shrink-0 ${m.ready ? "bg-muted text-muted-foreground" : "bg-warning/10 text-warning"}`}>
                          {m.ready ? "Hugging Face" : "Not installed"}
                        </span>
                      )}
                    </label>
                  );
                })}
              </div>
            </div>
          </div>
        </DialogContent>
      </Dialog>
    </div>
  );
}
