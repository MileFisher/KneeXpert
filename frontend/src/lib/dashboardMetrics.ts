import type { Patient } from "@/data/patients";

const GRADE_COLORS = [
  "hsl(215, 16%, 80%)",
  "hsl(217, 91%, 80%)",
  "hsl(217, 91%, 65%)",
  "hsl(217, 91%, 50%)",
  "hsl(217, 91%, 35%)",
];

export interface DashboardMetrics {
  stats: {
    totalPatients: number;
    recentPatients7d: number;
    pendingCount: number;
    urgentPendingCount: number;
    avgConfidence: number | null;
    flaggedCount: number;
    scansThisWeek: number;
    totalScans: number;
    confirmedReports: number;
  };
  gradeDistribution: { grade: string; count: number; color: string }[];
  weeklyTrend: { day: string; date: string; scans: number; confirmed: number }[];
  confidenceTrend: { month: string; avg: number }[];
}

function toIsoDate(d: Date): string {
  const year = d.getFullYear();
  const month = String(d.getMonth() + 1).padStart(2, "0");
  const day = String(d.getDate()).padStart(2, "0");
  return `${year}-${month}-${day}`;
}

export function computeDashboardMetrics(patients: Patient[], now = new Date()): DashboardMetrics {
  const today = new Date(now);
  today.setHours(12, 0, 0, 0);

  const last7Days: { iso: string; day: string }[] = [];
  for (let i = 6; i >= 0; i--) {
    const d = new Date(today);
    d.setDate(d.getDate() - i);
    last7Days.push({
      iso: toIsoDate(d),
      day: d.toLocaleDateString("en-US", { weekday: "short" }),
    });
  }
  const weekSet = new Set(last7Days.map(d => d.iso));

  const gradeCounts = [0, 0, 0, 0, 0];
  let recentPatients7d = 0;
  let pendingCount = 0;
  let urgentPendingCount = 0;
  let flaggedCount = 0;
  let confirmedReports = 0;
  let totalScans = 0;
  let scansThisWeek = 0;
  const confidences: number[] = [];

  const dailyScans = new Map<string, number>();
  const dailyConfirmed = new Map<string, number>();
  const monthlyConfs = new Map<string, number[]>();

  const pushMonthConf = (dateStr: string | undefined, value: number | null | undefined) => {
    if (!dateStr || value == null || Number.isNaN(value)) return;
    const key = dateStr.slice(0, 7);
    const list = monthlyConfs.get(key) ?? [];
    list.push(value);
    monthlyConfs.set(key, list);
  };

  for (const p of patients) {
    if (weekSet.has(p.lastVisit)) recentPatients7d++;
    if (p.status === "pending") {
      pendingCount++;
      if (p.painLevel >= 6) urgentPendingCount++;
    }
    if (p.status === "flagged") flaggedCount++;

    const finalGrade = p.report?.finalGrade ?? p.grade;
    if (finalGrade !== null && finalGrade >= 0 && finalGrade <= 4) {
      gradeCounts[finalGrade]++;
    }

    const conf = p.report?.aiConfidence ?? p.aiConfidence;
    if (conf !== null && conf !== undefined) {
      confidences.push(conf);
      pushMonthConf(p.report?.updatedAt ?? p.lastVisit, conf);
    }

    const confirmedDate = p.report?.doctorConfirmed ? p.report.updatedAt.slice(0, 10) : null;
    if (p.report?.doctorConfirmed) {
      confirmedReports++;
      if (confirmedDate && weekSet.has(confirmedDate)) {
        dailyConfirmed.set(confirmedDate, (dailyConfirmed.get(confirmedDate) ?? 0) + 1);
      }
    }

    totalScans += p.scans.length;
    for (const s of p.scans) {
      const sd = s.date.slice(0, 10);
      if (weekSet.has(sd)) {
        scansThisWeek++;
        dailyScans.set(sd, (dailyScans.get(sd) ?? 0) + 1);
      }
      pushMonthConf(sd, s.aiConfidence);
    }

    for (const ev of p.timeline) {
      const ed = ev.date.slice(0, 10);
      if (weekSet.has(ed) && (ev.type === "diagnosis" || ev.type === "report")) {
        dailyScans.set(ed, (dailyScans.get(ed) ?? 0) + 1);
      }
      if (weekSet.has(ed) && ev.type === "report" && ed !== confirmedDate) {
        dailyConfirmed.set(ed, (dailyConfirmed.get(ed) ?? 0) + 1);
      }
      if (ev.confidence != null) {
        pushMonthConf(ed, ev.confidence);
      }
    }
  }

  const avgConfidence = confidences.length
    ? Math.round((confidences.reduce((sum, c) => sum + c, 0) / confidences.length) * 10) / 10
    : null;

  const gradeDistribution = gradeCounts.map((count, i) => ({
    grade: `G${i}`,
    count,
    color: GRADE_COLORS[i],
  }));

  const weeklyTrend = last7Days.map(({ iso, day }) => ({
    day,
    date: iso,
    scans: dailyScans.get(iso) ?? 0,
    confirmed: dailyConfirmed.get(iso) ?? 0,
  }));

  const confidenceTrend: { month: string; avg: number }[] = [];
  const fallbackConf = avgConfidence ?? 0;
  for (let i = 5; i >= 0; i--) {
    const d = new Date(today.getFullYear(), today.getMonth() - i, 1);
    const key = `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}`;
    const values = monthlyConfs.get(key);
    const avg = values?.length
      ? Math.round((values.reduce((sum, v) => sum + v, 0) / values.length) * 10) / 10
      : fallbackConf;
    confidenceTrend.push({
      month: d.toLocaleDateString("en-US", { month: "short" }),
      avg,
    });
  }

  return {
    stats: {
      totalPatients: patients.length,
      recentPatients7d,
      pendingCount,
      urgentPendingCount,
      avgConfidence,
      flaggedCount,
      scansThisWeek,
      totalScans,
      confirmedReports,
    },
    gradeDistribution,
    weeklyTrend,
    confidenceTrend,
  };
}
