import { describe, expect, it } from "vitest";
import { computeDashboardMetrics } from "./dashboardMetrics";
import type { Patient } from "@/data/patients";

const NOW = new Date("2026-12-20T12:00:00");

function makePatient(overrides: Partial<Patient> = {}): Patient {
  return {
    id: "PT-1",
    name: "Test Patient",
    age: 55,
    gender: "Male",
    bmi: 25,
    history: "",
    symptoms: "",
    painLevel: 4,
    grade: 2,
    aiConfidence: 90,
    lastVisit: "2026-12-20",
    status: "analyzed",
    modality: "xray",
    scans: [{ id: "SCN-1", modality: "xray", date: "2026-12-20", view: "AP", region: "Right Knee", grade: 2, aiConfidence: 90, modelUsed: "DenseNet201", preprocessing: [] }],
    timeline: [{ date: "2026-12-20", type: "diagnosis", summary: "AI Classification: Grade 2 OA (90.0%)", grade: 2, confidence: 90 }],
    report: null,
    ...overrides,
  };
}

describe("computeDashboardMetrics", () => {
  it("updates confirmedReports, gradeDistribution, and today's weeklyTrend when a diagnosis is confirmed", () => {
    const before = computeDashboardMetrics([makePatient()], NOW);
    expect(before.stats.confirmedReports).toBe(0);
    expect(before.gradeDistribution[2].count).toBe(1);
    expect(before.gradeDistribution[3].count).toBe(0);
    expect(before.weeklyTrend[6].confirmed).toBe(0);

    const confirmed = makePatient({
      grade: 3,
      aiConfidence: 92,
      status: "confirmed",
      report: {
        aiGrade: 2,
        aiConfidence: 92,
        finalGrade: 3,
        modality: "xray",
        view: "AP",
        region: "Right Knee",
        inputFileName: "scan.png",
        findings: [],
        diagnosisSummary: "",
        modelUsed: "DenseNet201",
        doctorConfirmed: true,
        doctorOverride: true,
        updatedAt: "2026-12-20",
        version: 1,
      },
      timeline: [
        { date: "2026-12-20", type: "report", summary: "Report v1: Grade 3 OA (92.0%) — doctor override", grade: 3, confidence: 92 },
      ],
    });

    const after = computeDashboardMetrics([confirmed], NOW);
    expect(after.stats.confirmedReports).toBe(1);
    expect(after.stats.avgConfidence).toBe(92);
    expect(after.gradeDistribution[2].count).toBe(0);
    expect(after.gradeDistribution[3].count).toBe(1);
    expect(after.weeklyTrend[6].confirmed).toBe(1);
  });

  it("handles empty patient lists safely", () => {
    const empty = computeDashboardMetrics([], NOW);
    expect(empty.stats.totalPatients).toBe(0);
    expect(empty.stats.avgConfidence).toBeNull();
    expect(empty.weeklyTrend).toHaveLength(7);
    expect(empty.confidenceTrend).toHaveLength(6);
  });
});
