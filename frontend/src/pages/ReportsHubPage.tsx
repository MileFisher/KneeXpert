import { useEffect, useMemo, useState } from "react";
import { motion } from "framer-motion";
import {
  Search, FileText, Clock, AlertTriangle, CheckCircle2, Eye, Download,
  TrendingUp, TrendingDown, Minus, ArrowRight, ChevronLeft, ChevronRight, X,
} from "lucide-react";
import { Patient } from "@/data/patients";
import { usePatients } from "@/context/PatientContext";
import { GradeBadge } from "@/components/GradeBadge";
import { StatusBadge } from "@/components/StatusBadge";
import { ConfidenceGauge } from "@/components/ConfidenceGauge";
import { useNavigate } from "react-router-dom";
import { PieChart, Pie, Cell, Tooltip, ResponsiveContainer } from "recharts";
import { cn } from "@/lib/utils";

const anim = {
  hidden: { opacity: 0, y: 6 },
  visible: { opacity: 1, y: 0, transition: { duration: 0.25, staggerChildren: 0.04 } },
};
const item = { hidden: { opacity: 0, y: 4 }, visible: { opacity: 1, y: 0 } };

const RECENT_STORAGE_KEY = "kneexpert_recent_reports_v1";
const PAGE_SIZE = 8;

type TabFilter = "all" | "recent" | "review" | "pending" | "completed" | "overrides";
type GradeFilter = "all" | "0" | "1" | "2" | "3" | "4" | "ungraded";
type ModalityFilter = "all" | "xray" | "mri";
type SortBy = "newest" | "grade_desc" | "conf_asc" | "name_asc";

function loadRecentReports(): string[] {
  try {
    const raw = localStorage.getItem(RECENT_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.filter((id): id is string => typeof id === "string") : [];
  } catch {
    return [];
  }
}

function recordRecentReport(id: string, prev: string[]): string[] {
  const next = [id, ...prev.filter(x => x !== id)].slice(0, 10);
  try {
    localStorage.setItem(RECENT_STORAGE_KEY, JSON.stringify(next));
  } catch {
    // ignore storage quota errors
  }
  return next;
}

function getProgression(patient: Patient) {
  const diagnoses = patient.timeline.filter(e => e.type === "diagnosis" && e.grade !== undefined);
  if (diagnoses.length < 2) return { label: "Insufficient data", trend: 0 };
  const first = diagnoses[diagnoses.length - 1].grade!;
  const last = diagnoses[0].grade!;
  const diff = last - first;
  if (diff > 0) return { label: "Worsening", trend: 1 };
  if (diff < 0) return { label: "Improving", trend: -1 };
  return { label: "Stable", trend: 0 };
}

export default function ReportsHubPage() {
  const navigate = useNavigate();
  const { patients } = usePatients();
  const [recentIds, setRecentIds] = useState<string[]>(loadRecentReports);
  const [search, setSearch] = useState("");
  const [tabFilter, setTabFilter] = useState<TabFilter>("all");
  const [gradeFilter, setGradeFilter] = useState<GradeFilter>("all");
  const [modalityFilter, setModalityFilter] = useState<ModalityFilter>("all");
  const [sortBy, setSortBy] = useState<SortBy>("newest");
  const [page, setPage] = useState(1);

  useEffect(() => {
    setPage(1);
  }, [tabFilter, gradeFilter, modalityFilter, sortBy, search]);

  const needsReview = useMemo(
    () => patients.filter(p => p.status === "flagged" || (p.aiConfidence !== null && p.aiConfidence < 80)),
    [patients],
  );
  const pendingReports = useMemo(
    () => patients.filter(p => p.status === "pending" || !p.report?.doctorConfirmed),
    [patients],
  );
  const completedReports = useMemo(
    () => patients.filter(p => p.report?.doctorConfirmed),
    [patients],
  );
  const overrideReports = useMemo(
    () => patients.filter(p => p.report?.doctorOverride),
    [patients],
  );

  const statusBreakdown = useMemo(() => [
    { name: "Confirmed", value: completedReports.length, color: "hsl(160, 84%, 39%)" },
    { name: "Analyzed", value: patients.filter(p => p.status === "analyzed").length, color: "hsl(217, 91%, 60%)" },
    { name: "Flagged", value: patients.filter(p => p.status === "flagged").length, color: "hsl(38, 92%, 50%)" },
    { name: "Pending", value: pendingReports.length, color: "hsl(215, 16%, 70%)" },
  ], [patients, completedReports.length, pendingReports.length]);

  const filtered = useMemo(() => {
    let list = patients;
    if (tabFilter === "review") list = needsReview;
    else if (tabFilter === "pending") list = pendingReports;
    else if (tabFilter === "completed") list = completedReports;
    else if (tabFilter === "overrides") list = overrideReports;
    else if (tabFilter === "recent") {
      list = recentIds
        .map(id => patients.find(p => p.id === id))
        .filter((p): p is Patient => Boolean(p));
    }

    if (modalityFilter !== "all") {
      list = list.filter(p => (p.report?.modality ?? p.modality) === modalityFilter);
    }

    if (gradeFilter !== "all") {
      list = list.filter(p => {
        const g = p.report?.finalGrade ?? p.grade;
        return gradeFilter === "ungraded" ? g === null : g === Number(gradeFilter);
      });
    }

    if (search.trim()) {
      const s = search.toLowerCase();
      list = list.filter(p =>
        p.name.toLowerCase().includes(s) ||
        p.id.toLowerCase().includes(s) ||
        (p.report?.region ?? "").toLowerCase().includes(s),
      );
    }

    const sorted = [...list];
    if (sortBy === "newest") {
      sorted.sort((a, b) => (b.report?.updatedAt ?? b.lastVisit).localeCompare(a.report?.updatedAt ?? a.lastVisit));
    } else if (sortBy === "grade_desc") {
      sorted.sort((a, b) => ((b.report?.finalGrade ?? b.grade ?? -1) - (a.report?.finalGrade ?? a.grade ?? -1)));
    } else if (sortBy === "conf_asc") {
      sorted.sort((a, b) => ((a.report?.aiConfidence ?? a.aiConfidence ?? 999) - (b.report?.aiConfidence ?? b.aiConfidence ?? 999)));
    } else if (sortBy === "name_asc") {
      sorted.sort((a, b) => a.name.localeCompare(b.name));
    }
    return sorted;
  }, [patients, needsReview, pendingReports, completedReports, overrideReports, recentIds, tabFilter, modalityFilter, gradeFilter, search, sortBy]);

  const totalPages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const safePage = Math.min(page, totalPages);
  const startIdx = (safePage - 1) * PAGE_SIZE;
  const pageItems = filtered.slice(startIdx, startIdx + PAGE_SIZE);

  const hasActiveFilters =
    tabFilter !== "all" || gradeFilter !== "all" || modalityFilter !== "all" || sortBy !== "newest" || search.trim() !== "";

  const clearFilters = () => {
    setTabFilter("all");
    setGradeFilter("all");
    setModalityFilter("all");
    setSortBy("newest");
    setSearch("");
  };

  const openReport = (patientId: string) => {
    setRecentIds(prev => recordRecentReport(patientId, prev));
    navigate(`/reports/${patientId}`);
  };

  const tabs: { id: TabFilter; label: string; count: number }[] = [
    { id: "all", label: "All", count: patients.length },
    { id: "recent", label: "Recent", count: recentIds.filter(id => patients.some(p => p.id === id)).length },
    { id: "review", label: "Review", count: needsReview.length },
    { id: "pending", label: "Pending", count: pendingReports.length },
    { id: "completed", label: "Completed", count: completedReports.length },
    { id: "overrides", label: "Overrides", count: overrideReports.length },
  ];

  const summaryCards: { icon: typeof FileText; label: string; value: number; color: string; iconColor: string; target: TabFilter }[] = [
    { icon: FileText, label: "Total Reports", value: patients.length, color: "bg-primary/10", iconColor: "text-primary", target: "all" },
    { icon: AlertTriangle, label: "Needs Review", value: needsReview.length, color: "bg-warning/10", iconColor: "text-warning", target: "review" },
    { icon: Clock, label: "Pending", value: pendingReports.length, color: "bg-muted", iconColor: "text-muted-foreground", target: "pending" },
    { icon: CheckCircle2, label: "Completed", value: completedReports.length, color: "bg-success/10", iconColor: "text-success", target: "completed" },
  ];

  return (
    <div className="min-h-screen overflow-auto">
      <motion.div variants={anim} initial="hidden" animate="visible" className="p-4 sm:p-6 space-y-5 max-w-[1400px] mx-auto">
        {/* Header */}
        <motion.div variants={item} className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h1 className="text-xl sm:text-2xl font-semibold tracking-tight">Reports</h1>
            <p className="text-xs text-muted-foreground mt-0.5">Clinical diagnostic reports & documentation</p>
          </div>
          <button className="inline-flex items-center gap-2 px-4 py-2 rounded-lg border text-sm font-medium hover:bg-muted transition-colors self-start">
            <Download className="w-4 h-4" />Batch Export
          </button>
        </motion.div>

        {/* Summary Cards */}
        <motion.div variants={item} className="grid grid-cols-2 sm:grid-cols-4 gap-3">
          {summaryCards.map(c => (
            <button
              key={c.label}
              onClick={() => setTabFilter(c.target)}
              className={cn(
                "card-clinical text-left transition-colors hover:border-primary/40",
                tabFilter === c.target && "ring-1 ring-primary/40 border-primary/40",
              )}
            >
              <div className="flex items-center gap-3">
                <div className={cn("w-9 h-9 rounded-lg flex items-center justify-center", c.color)}>
                  <c.icon className={cn("w-4 h-4", c.iconColor)} />
                </div>
                <div>
                  <p className="text-xl font-semibold">{c.value}</p>
                  <p className="text-[10px] text-muted-foreground">{c.label}</p>
                </div>
              </div>
            </button>
          ))}
        </motion.div>

        {/* Chart + Priority Queue */}
        <motion.div variants={item} className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          <div className="card-clinical">
            <p className="section-header mb-3">Status Breakdown</p>
            <ResponsiveContainer width="100%" height={150}>
              <PieChart>
                <Pie data={statusBreakdown} dataKey="value" nameKey="name" cx="50%" cy="50%" innerRadius={35} outerRadius={60} strokeWidth={2} stroke="hsl(0, 0%, 100%)">
                  {statusBreakdown.map((e, i) => <Cell key={i} fill={e.color} />)}
                </Pie>
                <Tooltip contentStyle={{ fontSize: 11, borderRadius: 8 }} />
              </PieChart>
            </ResponsiveContainer>
            <div className="flex flex-wrap gap-2 mt-2 justify-center">
              {statusBreakdown.map(s => (
                <div key={s.name} className="flex items-center gap-1">
                  <div className="w-2 h-2 rounded-full" style={{ background: s.color }} />
                  <span className="text-[10px] text-muted-foreground">{s.name} ({s.value})</span>
                </div>
              ))}
            </div>
          </div>

          <div className="card-clinical lg:col-span-2">
            <div className="flex items-center justify-between mb-3">
              <p className="section-header">Priority Review Queue</p>
              <span className="text-[10px] px-2 py-0.5 rounded-full bg-warning/10 text-warning font-medium">{needsReview.length} cases</span>
            </div>
            {needsReview.length > 0 ? (
              <div className="space-y-2">
                {needsReview.slice(0, 4).map(p => (
                  <div key={p.id} onClick={() => openReport(p.id)} className="flex items-center gap-3 p-3 rounded-lg border hover:bg-muted/50 cursor-pointer transition-colors">
                    <div className="w-8 h-8 rounded-full bg-warning/10 flex items-center justify-center flex-shrink-0">
                      <AlertTriangle className="w-3.5 h-3.5 text-warning" />
                    </div>
                    <div className="flex-1 min-w-0">
                      <p className="text-sm font-medium truncate">{p.name} <span className="text-mono text-[10px] text-muted-foreground">{p.id}</span></p>
                      <p className="text-xs text-muted-foreground mt-0.5">{p.status === "flagged" ? "Flagged for review" : `Confidence: ${p.aiConfidence}%`}</p>
                    </div>
                    <GradeBadge grade={p.grade} />
                    <ArrowRight className="w-4 h-4 text-muted-foreground" />
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-sm text-muted-foreground text-center py-6">All reviewed ✓</p>
            )}
          </div>
        </motion.div>

        {/* Reports Table */}
        <motion.div variants={item} className="card-clinical !p-0 overflow-hidden">
          <div className="p-4 border-b space-y-3">
            <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-3">
              <div className="flex items-center gap-1 overflow-x-auto">
                {tabs.map(tab => (
                  <button
                    key={tab.id}
                    onClick={() => setTabFilter(tab.id)}
                    className={cn(
                      "px-3 py-1.5 rounded-lg text-xs font-medium transition-all whitespace-nowrap",
                      tabFilter === tab.id ? "bg-primary text-primary-foreground" : "text-muted-foreground hover:text-foreground hover:bg-muted",
                    )}
                  >
                    {tab.label} <span className="ml-1 text-[10px] opacity-70">{tab.count}</span>
                  </button>
                ))}
              </div>
              <div className="sm:ml-auto relative">
                <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-muted-foreground" />
                <input
                  placeholder="Search name, ID, region..."
                  value={search}
                  onChange={e => setSearch(e.target.value)}
                  className="pl-9 pr-3 py-1.5 rounded-lg border bg-background text-xs w-full sm:w-56 focus:outline-none focus:ring-2 focus:ring-ring/20 transition"
                />
              </div>
            </div>

            {/* Doctor Filter Controls */}
            <div className="flex flex-wrap items-center gap-2">
              <select
                value={gradeFilter}
                onChange={e => setGradeFilter(e.target.value as GradeFilter)}
                className="px-2.5 py-1.5 rounded-lg border bg-background text-xs focus:outline-none focus:ring-2 focus:ring-ring/20"
              >
                <option value="all">All Grades</option>
                <option value="0">Grade 0</option>
                <option value="1">Grade 1</option>
                <option value="2">Grade 2</option>
                <option value="3">Grade 3</option>
                <option value="4">Grade 4</option>
                <option value="ungraded">Ungraded</option>
              </select>

              <select
                value={modalityFilter}
                onChange={e => setModalityFilter(e.target.value as ModalityFilter)}
                className="px-2.5 py-1.5 rounded-lg border bg-background text-xs focus:outline-none focus:ring-2 focus:ring-ring/20"
              >
                <option value="all">All Modalities</option>
                <option value="xray">X-Ray</option>
                <option value="mri">MRI</option>
              </select>

              <select
                value={sortBy}
                onChange={e => setSortBy(e.target.value as SortBy)}
                className="px-2.5 py-1.5 rounded-lg border bg-background text-xs focus:outline-none focus:ring-2 focus:ring-ring/20"
              >
                <option value="newest">Sort: Newest</option>
                <option value="grade_desc">Sort: Highest Grade</option>
                <option value="conf_asc">Sort: Lowest Confidence</option>
                <option value="name_asc">Sort: Patient Name</option>
              </select>

              {hasActiveFilters && (
                <button
                  onClick={clearFilters}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs text-muted-foreground hover:text-foreground hover:bg-muted transition-colors"
                >
                  <X className="w-3 h-3" />Clear filters
                </button>
              )}
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full min-w-[780px]">
              <thead>
                <tr className="border-b">
                  <th className="text-left px-4 py-3 section-header">Patient</th>
                  <th className="text-left px-4 py-3 section-header">Modality</th>
                  <th className="text-left px-4 py-3 section-header">Grade</th>
                  <th className="text-left px-4 py-3 section-header">Confidence</th>
                  <th className="text-left px-4 py-3 section-header">Progression</th>
                  <th className="text-left px-4 py-3 section-header">Status</th>
                  <th className="text-left px-4 py-3 section-header">Date</th>
                  <th className="text-left px-4 py-3 section-header"></th>
                </tr>
              </thead>
              <tbody>
                {pageItems.map(patient => {
                  const report = patient.report;
                  const modality = report?.modality ?? patient.modality;
                  const prog = getProgression(patient);
                  const isRecent = recentIds.includes(patient.id);
                  return (
                    <tr key={patient.id} onClick={() => openReport(patient.id)} className="border-b last:border-0 cursor-pointer hover:bg-muted/50 transition-colors">
                      <td className="px-4 py-3">
                        <div className="flex items-center gap-2">
                          <div className="w-7 h-7 rounded-full bg-primary/10 flex items-center justify-center text-xs font-medium text-primary flex-shrink-0">
                            {patient.name.split(" ").slice(-1)[0][0]}
                          </div>
                          <div>
                            <p className="text-sm font-medium">{patient.name}</p>
                            <p className="text-mono text-[10px] text-muted-foreground">{patient.id}</p>
                          </div>
                          {isRecent && <Eye className="w-3 h-3 text-primary ml-1" />}
                        </div>
                      </td>
                      <td className="px-4 py-3">
                        <span className={cn(
                          "text-[10px] font-medium px-2 py-0.5 rounded-full uppercase",
                          modality === "mri" ? "bg-primary/10 text-primary" : "bg-muted text-foreground",
                        )}>
                          {modality === "mri" ? "MRI" : "X-Ray"}
                        </span>
                      </td>
                      <td className="px-4 py-3"><GradeBadge grade={report?.finalGrade ?? patient.grade} /></td>
                      <td className="px-4 py-3"><ConfidenceGauge value={report?.aiConfidence ?? patient.aiConfidence} /></td>
                      <td className="px-4 py-3">
                        <span className={cn("flex items-center gap-1 text-xs font-medium", prog.trend > 0 ? "text-destructive" : prog.trend < 0 ? "text-success" : "text-muted-foreground")}>
                          {prog.trend > 0 ? <TrendingUp className="w-3 h-3" /> : prog.trend < 0 ? <TrendingDown className="w-3 h-3" /> : <Minus className="w-3 h-3" />}
                          {prog.label}
                        </span>
                      </td>
                      <td className="px-4 py-3"><StatusBadge status={patient.status} /></td>
                      <td className="px-4 py-3 text-xs text-muted-foreground">
                        {report?.updatedAt || patient.lastVisit || "—"}
                        {report?.version ? <span className="block text-[10px] text-muted-foreground/70">v{report.version}</span> : null}
                      </td>
                      <td className="px-4 py-3">
                        <div className="flex items-center gap-1">
                          {report?.doctorOverride && <span className="text-[10px] px-1.5 py-0.5 rounded bg-warning/10 text-warning font-medium">Override</span>}
                          {report?.doctorConfirmed && !report?.doctorOverride && <span className="text-[10px] px-1.5 py-0.5 rounded bg-success/10 text-success font-medium">Confirmed</span>}
                          <ArrowRight className="w-4 h-4 text-muted-foreground" />
                        </div>
                      </td>
                    </tr>
                  );
                })}
                {filtered.length === 0 && (
                  <tr><td colSpan={8} className="px-4 py-12 text-center text-sm text-muted-foreground">No reports match your filters</td></tr>
                )}
              </tbody>
            </table>
          </div>

          {filtered.length > 0 && (
            <div className="flex flex-col sm:flex-row items-center justify-between gap-2 px-4 py-3 border-t text-xs text-muted-foreground">
              <span>
                Showing {startIdx + 1}–{Math.min(startIdx + PAGE_SIZE, filtered.length)} of {filtered.length}
              </span>
              <div className="flex items-center gap-2">
                <button
                  onClick={() => setPage(p => Math.max(1, p - 1))}
                  disabled={safePage <= 1}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md border hover:bg-muted disabled:opacity-40 disabled:pointer-events-none transition-colors"
                >
                  <ChevronLeft className="w-3.5 h-3.5" />Previous
                </button>
                <span className="px-2 font-medium text-foreground">
                  Page {safePage} of {totalPages}
                </span>
                <button
                  onClick={() => setPage(p => Math.min(totalPages, p + 1))}
                  disabled={safePage >= totalPages}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md border hover:bg-muted disabled:opacity-40 disabled:pointer-events-none transition-colors"
                >
                  Next<ChevronRight className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
          )}
        </motion.div>
      </motion.div>
    </div>
  );
}
