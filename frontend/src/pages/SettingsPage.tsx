import { useCallback, useEffect, useState } from "react";
import { motion } from "framer-motion";
import { useTheme } from "@/components/ThemeProvider";
import {
  Bell, Shield, Monitor, Palette, Cpu, RefreshCw,
  ToggleLeft, ToggleRight, Check, Lock, HardDrive, Trash2, BookOpen
} from "lucide-react";
import { resetTutorial } from "@/components/TutorialOverlay";
import { fetchBackboneHealth, type BackboneHealth } from "@/lib/diagnosticApi";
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
  const [loadingModels, setLoadingModels] = useState(false);
  const [showModelsDialog, setShowModelsDialog] = useState(false);

  const loadModels = useCallback(async () => {
    setLoadingModels(true);
    try {
      setHealth(await fetchBackboneHealth());
    } finally {
      setLoadingModels(false);
    }
  }, []);

  useEffect(() => {
    if (activeTab === "system" && !health && !loadingModels) {
      void loadModels();
    }
  }, [activeTab, health, loadingModels, loadModels]);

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
                            ? `${xrayCatalog.length} X-Ray · ${readyMriCount}/${mriModels.length} MRI models (${health.model_source ?? "local"})`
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

                  {[
                    { label: "Last Training", value: "2026-03-10" },
                    { label: "Database", value: "2847 images · 24 patients" },
                    { label: "Storage Used", value: "12.4 GB / 50 GB" },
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
        <DialogContent className="max-w-2xl max-h-[80vh] flex flex-col">
          <DialogHeader>
            <div className="flex items-center justify-between gap-2 pr-6">
              <div>
                <DialogTitle>Available AI Models</DialogTitle>
                <DialogDescription>
                  {health
                    ? `Source: ${health.model_source ?? "local"}${health.hf_model_repo ? ` · ${health.hf_model_repo}` : ""}`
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

          <div className="flex-1 overflow-y-auto space-y-5 pr-1">
            {/* X-Ray Models */}
            <div>
              <div className="flex items-center justify-between mb-2">
                <p className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">X-Ray Models (KL Grading)</p>
                <span className="text-xs text-muted-foreground">{xrayCatalog.length} available</span>
              </div>
              {xrayCatalog.length > 0 ? (
                <div className="divide-y rounded-lg border">
                  {xrayCatalog.map(m => (
                    <div key={m.id} className="flex items-center justify-between gap-3 px-3 py-2.5">
                      <div className="min-w-0">
                        <p className="text-sm font-medium truncate">{m.display_name}</p>
                        <p className="text-[11px] text-muted-foreground truncate">
                          {m.family}{m.gmacs ? ` · ${m.gmacs.toFixed(2)} GMACs` : ""}{m.params_m ? ` · ${m.params_m.toFixed(1)}M params` : ""}
                        </p>
                      </div>
                      <span className="text-[10px] font-medium px-2 py-0.5 rounded-full bg-primary/10 text-primary capitalize flex-shrink-0">
                        {m.source ?? "ready"}
                      </span>
                    </div>
                  ))}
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
                {mriModels.map(m => (
                  <div key={m.id} className="flex items-center justify-between gap-3 px-3 py-2.5">
                    <div>
                      <p className="text-sm font-medium">{m.name}</p>
                      <p className="text-[11px] text-muted-foreground">{m.role}</p>
                    </div>
                    <span
                      className={`text-[10px] font-medium px-2 py-0.5 rounded-full flex-shrink-0 ${
                        m.ready ? "bg-success/10 text-success" : "bg-muted text-muted-foreground"
                      }`}
                    >
                      {m.ready ? "Ready" : "Unavailable"}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </DialogContent>
      </Dialog>
    </div>
  );
}
