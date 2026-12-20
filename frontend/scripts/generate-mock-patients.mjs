import assert from "node:assert/strict";
import { writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const OUT_PATH = resolve(__dirname, "../src/data/mockPatients.json");

const VALID_MODALITIES = new Set(["xray", "mri"]);
const VALID_STATUSES = new Set(["pending", "analyzed", "confirmed", "flagged"]);
const VALID_NOTE_STATUSES = new Set(["pending", "accepted", "edited", "rejected"]);

function daysAgo(days) {
  const d = new Date();
  d.setHours(12, 0, 0, 0);
  d.setDate(d.getDate() - days);
  return d.toISOString().slice(0, 10);
}

function isoDaysAgo(days) {
  return `${daysAgo(days)}T09:30:00.000Z`;
}

const CITATIONS = {
  oarsi: {
    passageId: "OARSI-2019-P12",
    source: "OARSI Guidelines for Non-Surgical Management of Knee OA (2019)",
    url: "https://doi.org/10.1016/j.joca.2019.06.011",
  },
  acr: {
    passageId: "ACR-2019-P07",
    source: "ACR/AF Guideline for Management of Osteoarthritis of the Hand, Hip, and Knee (2019)",
    url: "https://doi.org/10.1002/art.41142",
  },
  nice: {
    passageId: "NICE-NG226-S14",
    source: "NICE Guideline NG226: Osteoarthritis in Over 16s (2022)",
    url: "https://www.nice.org.uk/guidance/ng226",
  },
};

const KL_FINDINGS = {
  0: [
    "Preserved tibiofemoral and patellofemoral joint spaces bilaterally.",
    "No marginal osteophytes, subchondral sclerosis, or cyst formation.",
  ],
  1: [
    "Doubtful joint space narrowing in the medial tibiofemoral compartment.",
    "Minimal possible osteophytic lipping at the tibial spine margins.",
  ],
  2: [
    "Definite small marginal osteophytes along the medial femoral condyle.",
    "Possible mild narrowing of the medial joint space with intact cortical alignment.",
  ],
  3: [
    "Multiple moderate osteophytes with definite medial compartment joint space narrowing.",
    "Mild subchondral sclerosis and early tibial plateau flattening.",
  ],
  4: [
    "Large marginal osteophytes with marked bone-on-bone joint space obliteration.",
    "Severe subchondral sclerosis and definite varus joint deformity.",
  ],
};

const KL_SUMMARIES = {
  0: "No radiographic evidence of knee osteoarthritis (KL Grade 0). Routine preventive counseling advised.",
  1: "Early doubtful knee osteoarthritis features (KL Grade 1). Conservative monitoring and low-impact activity recommended.",
  2: "Minimal definite knee osteoarthritis (KL Grade 2). Structured exercise therapy and symptom management advised.",
  3: "Moderate knee osteoarthritis (KL Grade 3). Combine structured physiotherapy, weight management, and analgesia review.",
  4: "Severe end-stage knee osteoarthritis (KL Grade 4). Orthopedic surgical consultation recommended alongside pain control.",
};

function makeFusion(xrayGrade, xrayConf, mriGrade, mriConf) {
  const total = xrayConf + mriConf;
  const wx = Number((xrayConf / total).toFixed(3));
  const wm = Number((1 - wx).toFixed(3));
  const weightedMean = Number(((xrayGrade * xrayConf + mriGrade * mriConf) / total).toFixed(2));
  const gap = Math.abs(xrayGrade - mriGrade);
  return {
    grade: Math.floor(weightedMean + 0.5),
    weighted_mean: weightedMean,
    confidence: Number(((xrayConf + mriConf) / 2).toFixed(1)),
    agreement: gap >= 2 ? "discordant" : "concordant",
    grade_gap: gap,
    weights: { xray: wx, mri: wm },
    studies: [
      { modality: "xray", grade: xrayGrade, confidence: xrayConf },
      {
        modality: "mri",
        grade: mriGrade,
        confidence: mriConf,
        positive_labels:
          mriGrade >= 3
            ? [
                { name: "Cartilage Lesion (3)", probability: 0.84 },
                { name: "Effusion", probability: 0.72 },
              ]
            : [{ name: "Cartilage Lesion (2A)", probability: 0.68 }],
      },
    ],
    method: "confidence_weighted",
  };
}

function makeNote({
  id,
  modality,
  status,
  grade,
  days,
  groundingScore,
  gateAttempts = 1,
  text,
  reviewedText,
  rejectionReason,
  nextSteps,
  citations,
}) {
  const note = {
    noteId: id,
    modality,
    generatedText: text,
    nextSteps,
    status,
    groundingScore,
    gateAttempts,
    fallbackReason: null,
    generatedBy: "meditron3-8b via Ollama",
    citations,
    generatedAt: isoDaysAgo(days),
  };
  if (status !== "pending") {
    note.reviewedBy = "Dr. Quốc Châu";
    note.reviewedAt = `${daysAgo(days)}T11:15:00.000Z`;
  }
  if (status === "edited" && reviewedText) note.reviewedText = reviewedText;
  if (status === "rejected" && rejectionReason) note.rejectionReason = rejectionReason;
  return note;
}

function makeReport({
  id,
  aiGrade,
  finalGrade = aiGrade,
  confidence,
  modality,
  view,
  region,
  modelUsed,
  confirmed,
  override = false,
  overrideNotes,
  days,
  version,
  findings,
  summary,
  fusion,
  clinicalNotes,
}) {
  const report = {
    aiGrade,
    aiConfidence: confidence,
    finalGrade,
    modality,
    view,
    region,
    inputFileName: `${id}_${modality}.${modality === "mri" ? "nii.gz" : "png"}`,
    findings: findings ?? KL_FINDINGS[finalGrade],
    diagnosisSummary: summary ?? KL_SUMMARIES[finalGrade],
    modelUsed,
    doctorConfirmed: confirmed,
    doctorOverride: override,
    updatedAt: daysAgo(days),
    version,
  };
  if (overrideNotes) report.overrideNotes = overrideNotes;
  if (fusion) report.fusion = fusion;
  if (clinicalNotes) report.clinicalNotes = clinicalNotes;
  return report;
}

const mockPatients = [
  // 1 — index 0 kept as PT-8842 for generateReportPDF.test.ts
  {
    id: "PT-8842",
    name: "Nguyễn Văn An",
    age: 65,
    gender: "Male",
    bmi: 27.3,
    history: "Chronic bilateral knee pain, 3 years. Previous meniscus repair (2019).",
    symptoms: "Morning stiffness >30min, crepitus on flexion, reduced ROM.",
    painLevel: 7,
    grade: 3,
    aiConfidence: 94.2,
    lastVisit: daysAgo(0),
    status: "confirmed",
    modality: "xray",
    scans: [
      { id: "SCN-8842-01", modality: "xray", date: daysAgo(0), view: "AP", region: "Bilateral Knee", grade: 3, aiConfidence: 94.2, modelUsed: "DenseNet201 + ResNet50 + VGG19-BN", preprocessing: ["CLAHE", "Denoise", "Normalization"] },
      { id: "SCN-8842-02", modality: "mri", date: daysAgo(1), view: "Sagittal", region: "Bilateral Knee", grade: 3, aiConfidence: 91.4, modelUsed: "MACS-Net + DeiT-S", artifactRemoval: { applied: true, method: "MACS-Net", dataset: "KMAR-50K", qualityScore: 90 }, preprocessing: ["Artifact Removal (MACS-Net)", "Normalization"] },
      { id: "SCN-8842-03", modality: "xray", date: daysAgo(124), view: "AP", region: "Bilateral Knee", grade: 2, aiConfidence: 87.2, modelUsed: "DenseNet201 + ResNet50 + VGG19-BN", preprocessing: ["CLAHE", "Denoise"] },
    ],
    timeline: [
      { date: daysAgo(0), type: "report", summary: "Report v2: Grade 3 OA (94.2%) — confirmed", grade: 3, confidence: 94.2 },
      { date: daysAgo(0), type: "diagnosis", summary: "AI Classification: Grade 3 OA (94.2%)", grade: 3, confidence: 94.2 },
      { date: daysAgo(1), type: "scan", summary: "Bilateral sagittal MRI uploaded for fusion" },
      { date: daysAgo(124), type: "report", summary: "Report v1: Grade 2 OA (87.2%) — confirmed", grade: 2, confidence: 87.2 },
      { date: daysAgo(124), type: "diagnosis", summary: "AI Classification: Grade 2 OA (87.2%)", grade: 2, confidence: 87.2 },
    ],
    report: makeReport({
      id: "PT-8842",
      aiGrade: 3,
      confidence: 94.2,
      modality: "xray",
      view: "AP",
      region: "Bilateral Knee",
      modelUsed: "DenseNet201 + ResNet50 + VGG19-BN",
      confirmed: true,
      days: 0,
      version: 2,
      fusion: makeFusion(3, 94.2, 3, 91.4),
      clinicalNotes: [
        makeNote({
          id: "note-8842-comb",
          modality: "combined",
          status: "accepted",
          grade: 3,
          days: 0,
          groundingScore: 0.91,
          text: "Combined X-ray and MRI findings confirm concordant KL Grade 3 moderate knee osteoarthritis. Prioritize structured land-based exercise, weight management, and topical NSAID therapy before considering intra-articular corticosteroids.",
          nextSteps: [
            "Refer to outpatient physiotherapy for 8-week quadriceps strengthening.",
            "Initiate topical diclofenac gel as first-line pharmacologic option.",
            "Re-evaluate symptoms and functional score in 12 weeks.",
          ],
          citations: [CITATIONS.oarsi, CITATIONS.acr],
        }),
      ],
    }),
  },
  // 2
  {
    id: "PT-7291",
    name: "Trần Thị Mai",
    age: 52,
    gender: "Female",
    bmi: 24.1,
    history: "No prior knee conditions. Family history of OA.",
    symptoms: "Intermittent pain after prolonged walking, mild swelling.",
    painLevel: 4,
    grade: 2,
    aiConfidence: 87.6,
    lastVisit: daysAgo(1),
    status: "analyzed",
    modality: "mri",
    scans: [
      { id: "SCN-7291-01", modality: "mri", date: daysAgo(1), view: "Sagittal", region: "Right Knee", grade: 2, aiConfidence: 87.6, modelUsed: "MACS-Net + DeiT-S", artifactRemoval: { applied: true, method: "MACS-Net", dataset: "KMAR-50K", qualityScore: 92 }, preprocessing: ["Artifact Removal (MACS-Net)", "Normalization"] },
      { id: "SCN-7291-02", modality: "xray", date: daysAgo(30), view: "AP", region: "Right Knee", grade: 2, aiConfidence: 88.4, modelUsed: "DenseNet201 + ResNet50 + VGG19-BN", preprocessing: ["CLAHE", "Denoise", "Normalization"] },
    ],
    timeline: [
      { date: daysAgo(1), type: "diagnosis", summary: "AI Classification: Grade 2 OA (87.6%) — pending review", grade: 2, confidence: 87.6 },
      { date: daysAgo(1), type: "scan", summary: "Right knee sagittal MRI uploaded" },
      { date: daysAgo(30), type: "diagnosis", summary: "AI Classification: Grade 2 OA (88.4%)", grade: 2, confidence: 88.4 },
    ],
    report: makeReport({
      id: "PT-7291",
      aiGrade: 2,
      confidence: 87.6,
      modality: "mri",
      view: "Sagittal",
      region: "Right Knee",
      modelUsed: "MACS-Net + DeiT-S",
      confirmed: false,
      days: 1,
      version: 1,
      fusion: makeFusion(2, 88.4, 2, 87.6),
      clinicalNotes: [
        makeNote({
          id: "note-7291-mri",
          modality: "mri",
          status: "pending",
          grade: 2,
          days: 1,
          groundingScore: 0.84,
          text: "MRI demonstrates mild medial cartilage thinning consistent with KL Grade 2 osteoarthritis without full-thickness defect. Non-pharmacologic core care remains primary management.",
          nextSteps: [
            "Encourage low-impact aerobic exercise and neuromuscular training.",
            "Schedule clinical review to finalize Grade 2 confirmation.",
          ],
          citations: [CITATIONS.oarsi, CITATIONS.nice],
        }),
      ],
    }),
  },
  // 3
  {
    id: "PT-6105",
    name: "Lê Hoàng Dũng",
    age: 71,
    gender: "Male",
    bmi: 30.2,
    history: "Bilateral knee OA diagnosed 2020. Total knee replacement (L) 2023.",
    symptoms: "Right knee: severe pain at rest, bone-on-bone sensation.",
    painLevel: 9,
    grade: 4,
    aiConfidence: 97.8,
    lastVisit: daysAgo(2),
    status: "confirmed",
    modality: "xray",
    scans: [
      { id: "SCN-6105-01", modality: "xray", date: daysAgo(2), view: "AP", region: "Right Knee", grade: 4, aiConfidence: 97.8, modelUsed: "DenseNet201 + ResNet50 + VGG19-BN", preprocessing: ["CLAHE", "Denoise", "Normalization"] },
      { id: "SCN-6105-02", modality: "xray", date: daysAgo(92), view: "Lateral", region: "Right Knee", grade: 3, aiConfidence: 88.9, modelUsed: "DenseNet201 + ResNet50 + VGG19-BN", preprocessing: ["CLAHE", "Denoise"] },
    ],
    timeline: [
      { date: daysAgo(2), type: "report", summary: "Report v2: Grade 4 OA (97.8%) — confirmed", grade: 4, confidence: 97.8 },
      { date: daysAgo(2), type: "diagnosis", summary: "AI Classification: Grade 4 OA (97.8%)", grade: 4, confidence: 97.8 },
      { date: daysAgo(92), type: "report", summary: "Report v1: Grade 3 OA (88.9%) — confirmed", grade: 3, confidence: 88.9 },
    ],
    report: makeReport({
      id: "PT-6105",
      aiGrade: 4,
      confidence: 97.8,
      modality: "xray",
      view: "AP",
      region: "Right Knee",
      modelUsed: "DenseNet201 + ResNet50 + VGG19-BN",
      confirmed: true,
      days: 2,
      version: 2,
      clinicalNotes: [
        makeNote({
          id: "note-6105-xray",
          modality: "xray",
          status: "edited",
          grade: 4,
          days: 2,
          groundingScore: 0.89,
          gateAttempts: 2,
          text: "Severe KL Grade 4 OA with bone-on-bone contact. Recommend orthopedic referral for total knee arthroplasty evaluation and interim NSAIDs.",
          reviewedText: "Severe KL Grade 4 OA of the right knee with bone-on-bone medial contact, contralateral TKA (2023). Refer urgently to orthopedics for TKA planning; caution against systemic NSAIDs given age/renal review and optimize acetaminophen + physical aids.",
          nextSteps: [
            "Urgent orthopedic arthroplasty consultation.",
            "Assess walking aid fit and fall-prevention support.",
            "Review renal panel before systemic analgesics.",
          ],
          citations: [CITATIONS.nice, CITATIONS.acr],
        }),
      ],
    }),
  },
  // 4
  {
    id: "PT-5530",
    name: "Phạm Minh Châu",
    age: 45,
    gender: "Female",
    bmi: 22.8,
    history: "ACL reconstruction (2018). Active runner.",
    symptoms: "Mild discomfort after exercise, no swelling.",
    painLevel: 2,
    grade: 1,
    aiConfidence: 72.3,
    lastVisit: daysAgo(3),
    status: "flagged",
    modality: "mri",
    scans: [
      { id: "SCN-5530-01", modality: "mri", date: daysAgo(3), view: "Sagittal", region: "Bilateral Knee", grade: 1, aiConfidence: 72.3, modelUsed: "MACS-Net + DeiT-S", artifactRemoval: { applied: true, method: "MACS-Net", dataset: "KMAR-50K", qualityScore: 78 }, preprocessing: ["Artifact Removal (MACS-Net)", "Denoise", "Normalization"] },
      { id: "SCN-5530-02", modality: "mri", date: daysAgo(62), view: "Axial", region: "Bilateral Knee", grade: 1, aiConfidence: 84.5, modelUsed: "MACS-Net + DeiT-S", artifactRemoval: { applied: true, method: "MACS-Net", dataset: "KMAR-50K", qualityScore: 81 }, preprocessing: ["Artifact Removal (MACS-Net)", "Normalization"] },
    ],
    timeline: [
      { date: daysAgo(3), type: "note", summary: "Flagged: Low confidence (72.3%). Doctor review pending." },
      { date: daysAgo(3), type: "diagnosis", summary: "AI Classification: Grade 1 OA (72.3%)", grade: 1, confidence: 72.3 },
      { date: daysAgo(62), type: "diagnosis", summary: "AI Classification: Grade 1 OA (84.5%)", grade: 1, confidence: 84.5 },
    ],
    report: makeReport({
      id: "PT-5530",
      aiGrade: 1,
      confidence: 72.3,
      modality: "mri",
      view: "Sagittal",
      region: "Bilateral Knee",
      modelUsed: "MACS-Net + DeiT-S",
      confirmed: false,
      days: 3,
      version: 1,
    }),
  },
  // 5
  {
    id: "PT-4417",
    name: "Võ Thanh Sơn",
    age: 58,
    gender: "Male",
    bmi: 26.5,
    history: "Type 2 Diabetes. Hypertension. Sedentary lifestyle.",
    symptoms: "Bilateral knee pain, worse on stairs. Morning stiffness.",
    painLevel: 6,
    grade: null,
    aiConfidence: null,
    lastVisit: daysAgo(1),
    status: "pending",
    modality: "xray",
    scans: [{ id: "SCN-4417-01", modality: "xray", date: daysAgo(1), view: "AP", region: "Bilateral Knee", grade: null, aiConfidence: null, modelUsed: "Pending", preprocessing: [] }],
    timeline: [{ date: daysAgo(1), type: "scan", summary: "Bilateral AP knee X-ray uploaded. Awaiting analysis." }],
    report: null,
  },
  // 6
  {
    id: "PT-9901",
    name: "Lý Thị Hoa",
    age: 48,
    gender: "Female",
    bmi: 24.1,
    history: "Right knee effusion for 6 months. No prior knee surgery.",
    symptoms: "Intermittent swelling after standing, occasional locking sensation.",
    painLevel: 5,
    grade: null,
    aiConfidence: null,
    lastVisit: daysAgo(0),
    status: "pending",
    modality: "mri",
    scans: [{ id: "SCN-9901-01", modality: "mri", date: daysAgo(0), view: "Axial", region: "Right Knee", grade: null, aiConfidence: null, modelUsed: "Pending", preprocessing: [] }],
    timeline: [{ date: daysAgo(0), type: "scan", summary: "Right knee MRI ordered. Ready for MACS-Net + DeiT-S analysis." }],
    report: null,
  },
  // 7
  {
    id: "PT-9902",
    name: "Đặng Văn Khôi",
    age: 61,
    gender: "Male",
    bmi: 28.4,
    history: "Occupational knee load (construction). Family history of osteoarthritis.",
    symptoms: "Progressive medial knee pain, crepitus, reduced flexion.",
    painLevel: 6,
    grade: null,
    aiConfidence: null,
    lastVisit: daysAgo(2),
    status: "pending",
    modality: "xray",
    scans: [{ id: "SCN-9902-01", modality: "xray", date: daysAgo(2), view: "AP", region: "Left Knee", grade: null, aiConfidence: null, modelUsed: "Pending", preprocessing: [] }],
    timeline: [{ date: daysAgo(2), type: "scan", summary: "Left knee AP X-ray uploaded. Awaiting ensemble analysis." }],
    report: null,
  },
  // 8 — G0 confirmed
  {
    id: "PT-3810",
    name: "Bùi Thị Lan",
    age: 39,
    gender: "Female",
    bmi: 21.4,
    history: "Routine athletic screening. No history of knee injury.",
    symptoms: "Asymptomatic; occasional tightness after long hikes.",
    painLevel: 1,
    grade: 0,
    aiConfidence: 96.4,
    lastVisit: daysAgo(4),
    status: "confirmed",
    modality: "xray",
    scans: [{ id: "SCN-3810-01", modality: "xray", date: daysAgo(4), view: "AP", region: "Bilateral Knee", grade: 0, aiConfidence: 96.4, modelUsed: "ConvNeXt-Tiny + Swin-Tiny", preprocessing: ["CLAHE", "Normalization"] }],
    timeline: [
      { date: daysAgo(4), type: "report", summary: "Report v1: Grade 0 OA (96.4%) — confirmed", grade: 0, confidence: 96.4 },
      { date: daysAgo(4), type: "diagnosis", summary: "AI Classification: Grade 0 OA (96.4%)", grade: 0, confidence: 96.4 },
    ],
    report: makeReport({
      id: "PT-3810",
      aiGrade: 0,
      confidence: 96.4,
      modality: "xray",
      view: "AP",
      region: "Bilateral Knee",
      modelUsed: "ConvNeXt-Tiny + Swin-Tiny",
      confirmed: true,
      days: 4,
      version: 1,
    }),
  },
  // 9 — G3 confirmed override + discordant fusion + accepted note
  {
    id: "PT-3945",
    name: "Hồ Minh Đức",
    age: 67,
    gender: "Male",
    bmi: 29.1,
    history: "Moderate right knee OA followed conservatively with PT.",
    symptoms: "Weight-bearing ache, reduced stair descent speed.",
    painLevel: 6,
    grade: 3,
    aiConfidence: 92.8,
    lastVisit: daysAgo(1),
    status: "confirmed",
    modality: "mri",
    scans: [
      { id: "SCN-3945-01", modality: "mri", date: daysAgo(1), view: "Sagittal", region: "Right Knee", grade: 3, aiConfidence: 92.8, modelUsed: "MACS-Net + DeiT-S", artifactRemoval: { applied: true, method: "MACS-Net", dataset: "KMAR-50K", qualityScore: 93 }, preprocessing: ["Artifact Removal (MACS-Net)", "Normalization"] },
      { id: "SCN-3945-02", modality: "xray", date: daysAgo(92), view: "AP", region: "Right Knee", grade: 1, aiConfidence: 87.9, modelUsed: "ResNet50 (Deep MLP)", preprocessing: ["CLAHE", "Denoise"] },
    ],
    timeline: [
      { date: daysAgo(1), type: "report", summary: "Report v2: Grade 3 OA (92.8%) — doctor override", grade: 3, confidence: 92.8 },
      { date: daysAgo(1), type: "diagnosis", summary: "AI Classification: Grade 2 OA (92.8%)", grade: 2, confidence: 92.8 },
      { date: daysAgo(92), type: "diagnosis", summary: "AI Classification: Grade 1 OA (87.9%)", grade: 1, confidence: 87.9 },
    ],
    report: makeReport({
      id: "PT-3945",
      aiGrade: 2,
      finalGrade: 3,
      confidence: 92.8,
      modality: "mri",
      view: "Sagittal",
      region: "Right Knee",
      modelUsed: "MACS-Net + DeiT-S",
      confirmed: true,
      override: true,
      overrideNotes: "Subchondral sclerosis and focal full-thickness cartilage loss justify Grade 3.",
      days: 1,
      version: 2,
      fusion: makeFusion(1, 87.9, 3, 92.8),
      clinicalNotes: [
        makeNote({
          id: "note-3945-comb",
          modality: "combined",
          status: "edited",
          grade: 3,
          days: 1,
          groundingScore: 0.86,
          gateAttempts: 2,
          text: "Discordant X-ray (Grade 1) and MRI (Grade 3) findings noted. Follow MRI severity with conservative management.",
          reviewedText: "Discordance of 2 KL grades between AP X-ray (G1) and sagittal MRI (G3); MRI reveals focal full-thickness cartilage defect not captured radiographically. Manage as Grade 3 OA with PT and weight-reduction counseling.",
          nextSteps: [
            "Obtain repeat weight-bearing Rosenberg view at next visit.",
            "Continue supervised physiotherapy and track WOMAC score.",
          ],
          citations: [CITATIONS.oarsi, CITATIONS.acr],
        }),
      ],
    }),
  },
  // 10 — G1 confirmed (improving)
  {
    id: "PT-4022",
    name: "Ngô Thị Thanh Hương",
    age: 56,
    gender: "Female",
    bmi: 25.8,
    history: "Hypertension. Prior hyaluronic acid injection 8 months ago.",
    symptoms: "Mild stiffness after sitting >1 hour; responsive to NSAIDs.",
    painLevel: 3,
    grade: 1,
    aiConfidence: 89.5,
    lastVisit: daysAgo(5),
    status: "confirmed",
    modality: "xray",
    scans: [
      { id: "SCN-4022-01", modality: "xray", date: daysAgo(5), view: "AP", region: "Left Knee", grade: 1, aiConfidence: 89.5, modelUsed: "DenseNet201 + ResNet50 + VGG19-BN", preprocessing: ["CLAHE", "Normalization"] },
      { id: "SCN-4022-02", modality: "xray", date: daysAgo(155), view: "AP", region: "Left Knee", grade: 2, aiConfidence: 84.1, modelUsed: "DenseNet201 + ResNet50 + VGG19-BN", preprocessing: ["CLAHE", "Denoise"] },
    ],
    timeline: [
      { date: daysAgo(5), type: "report", summary: "Report v2: Grade 1 OA (89.5%) — confirmed", grade: 1, confidence: 89.5 },
      { date: daysAgo(5), type: "diagnosis", summary: "AI Classification: Grade 1 OA (89.5%)", grade: 1, confidence: 89.5 },
      { date: daysAgo(155), type: "report", summary: "Report v1: Grade 2 OA (84.1%) — confirmed", grade: 2, confidence: 84.1 },
    ],
    report: makeReport({
      id: "PT-4022",
      aiGrade: 1,
      confidence: 89.5,
      modality: "xray",
      view: "AP",
      region: "Left Knee",
      modelUsed: "DenseNet201 + ResNet50 + VGG19-BN",
      confirmed: true,
      days: 5,
      version: 2,
    }),
  },
  // 11 — G4 analyzed
  {
    id: "PT-4158",
    name: "Dương Quốc Bảo",
    age: 63,
    gender: "Male",
    bmi: 31.0,
    history: "Obesity class I. Bilateral varus alignment.",
    symptoms: "Constant medial ache, difficulty squatting.",
    painLevel: 8,
    grade: 4,
    aiConfidence: 95.6,
    lastVisit: daysAgo(3),
    status: "analyzed",
    modality: "xray",
    scans: [{ id: "SCN-4158-01", modality: "xray", date: daysAgo(3), view: "AP", region: "Bilateral Knee", grade: 4, aiConfidence: 95.6, modelUsed: "ConvNeXt-Tiny + Swin-Tiny", preprocessing: ["CLAHE", "Denoise", "Normalization"] }],
    timeline: [
      { date: daysAgo(3), type: "diagnosis", summary: "AI Classification: Grade 4 OA (95.6%) — pending review", grade: 4, confidence: 95.6 },
      { date: daysAgo(3), type: "scan", summary: "Weight-bearing AP bilateral knee X-ray uploaded" },
    ],
    report: makeReport({
      id: "PT-4158",
      aiGrade: 4,
      confidence: 95.6,
      modality: "xray",
      view: "AP",
      region: "Bilateral Knee",
      modelUsed: "ConvNeXt-Tiny + Swin-Tiny",
      confirmed: false,
      days: 3,
      version: 1,
    }),
  },
  // 12 — G0 analyzed
  {
    id: "PT-4276",
    name: "Phan Thị Thu",
    age: 42,
    gender: "Female",
    bmi: 22.1,
    history: "Recreational badminton player. Minor sprain 2 years ago.",
    symptoms: "No resting pain; mild click on deep knee bend.",
    painLevel: 2,
    grade: 0,
    aiConfidence: 93.1,
    lastVisit: daysAgo(6),
    status: "analyzed",
    modality: "mri",
    scans: [{ id: "SCN-4276-01", modality: "mri", date: daysAgo(6), view: "Coronal", region: "Right Knee", grade: 0, aiConfidence: 93.1, modelUsed: "MACS-Net + DeiT-S", artifactRemoval: { applied: true, method: "MACS-Net", dataset: "KMAR-50K", qualityScore: 91 }, preprocessing: ["Artifact Removal (MACS-Net)", "Normalization"] }],
    timeline: [
      { date: daysAgo(6), type: "diagnosis", summary: "AI Classification: Grade 0 OA (93.1%) — pending review", grade: 0, confidence: 93.1 },
      { date: daysAgo(6), type: "scan", summary: "Right knee coronal MRI uploaded" },
    ],
    report: makeReport({
      id: "PT-4276",
      aiGrade: 0,
      confidence: 93.1,
      modality: "mri",
      view: "Coronal",
      region: "Right Knee",
      modelUsed: "MACS-Net + DeiT-S",
      confirmed: false,
      days: 6,
      version: 1,
    }),
  },
  // 13 — G3 flagged + rejected note
  {
    id: "PT-4389",
    name: "Vũ Hoàng Nam",
    age: 69,
    gender: "Male",
    bmi: 27.9,
    history: "Previous partial meniscectomy (L, 2016). Mild hypertension.",
    symptoms: "Night pain, swelling after prolonged standing.",
    painLevel: 7,
    grade: 3,
    aiConfidence: 76.4,
    lastVisit: daysAgo(2),
    status: "flagged",
    modality: "xray",
    scans: [
      { id: "SCN-4389-01", modality: "xray", date: daysAgo(2), view: "AP", region: "Left Knee", grade: 3, aiConfidence: 76.4, modelUsed: "DenseNet201 + ResNet50 + VGG19-BN", preprocessing: ["CLAHE", "Denoise", "Normalization"] },
      { id: "SCN-4389-02", modality: "xray", date: daysAgo(62), view: "AP", region: "Left Knee", grade: 2, aiConfidence: 85.4, modelUsed: "ResNet50 (Deep MLP)", preprocessing: ["CLAHE", "Normalization"] },
    ],
    timeline: [
      { date: daysAgo(2), type: "note", summary: "Flagged: Model disagreement / low confidence (76.4%)." },
      { date: daysAgo(2), type: "diagnosis", summary: "AI Classification: Grade 3 OA (76.4%)", grade: 3, confidence: 76.4 },
      { date: daysAgo(62), type: "diagnosis", summary: "AI Classification: Grade 2 OA (85.4%)", grade: 2, confidence: 85.4 },
    ],
    report: makeReport({
      id: "PT-4389",
      aiGrade: 3,
      confidence: 76.4,
      modality: "xray",
      view: "AP",
      region: "Left Knee",
      modelUsed: "DenseNet201 + ResNet50 + VGG19-BN",
      confirmed: false,
      days: 2,
      version: 1,
      clinicalNotes: [
        makeNote({
          id: "note-4389-xray",
          modality: "xray",
          status: "rejected",
          grade: 3,
          days: 2,
          groundingScore: 0.74,
          gateAttempts: 2,
          text: "Proceed directly to oral opioids for nocturnal knee pain and schedule knee replacement within 4 weeks.",
          rejectionReason: "Inappropriate first-line recommendation — guideline discourages routine opioids and premature surgical referral without confirming grade.",
          nextSteps: ["Review low-confidence radiograph manually before issuing management plan."],
          citations: [CITATIONS.oarsi],
        }),
      ],
    }),
  },
  // 14 — G2 confirmed (stable)
  {
    id: "PT-4510",
    name: "Trịnh Mỹ Linh",
    age: 54,
    gender: "Female",
    bmi: 24.9,
    history: "Post-menopausal osteopenia. Low-impact exercise program.",
    symptoms: "Bilateral knee stiffness lasting 20 minutes each morning.",
    painLevel: 4,
    grade: 2,
    aiConfidence: 90.2,
    lastVisit: daysAgo(4),
    status: "confirmed",
    modality: "xray",
    scans: [
      { id: "SCN-4510-01", modality: "xray", date: daysAgo(4), view: "AP", region: "Bilateral Knee", grade: 2, aiConfidence: 90.2, modelUsed: "ConvNeXt-Tiny + Swin-Tiny", preprocessing: ["CLAHE", "Normalization"] },
      { id: "SCN-4510-02", modality: "xray", date: daysAgo(124), view: "AP", region: "Bilateral Knee", grade: 2, aiConfidence: 85.8, modelUsed: "DenseNet201 + ResNet50 + VGG19-BN", preprocessing: ["CLAHE"] },
    ],
    timeline: [
      { date: daysAgo(4), type: "report", summary: "Report v2: Grade 2 OA (90.2%) — confirmed", grade: 2, confidence: 90.2 },
      { date: daysAgo(4), type: "diagnosis", summary: "AI Classification: Grade 2 OA (90.2%)", grade: 2, confidence: 90.2 },
      { date: daysAgo(124), type: "report", summary: "Report v1: Grade 2 OA (85.8%) — confirmed", grade: 2, confidence: 85.8 },
    ],
    report: makeReport({
      id: "PT-4510",
      aiGrade: 2,
      confidence: 90.2,
      modality: "xray",
      view: "AP",
      region: "Bilateral Knee",
      modelUsed: "ConvNeXt-Tiny + Swin-Tiny",
      confirmed: true,
      days: 4,
      version: 2,
    }),
  },
  // 15 — G2 flagged
  {
    id: "PT-4621",
    name: "Lâm Gia Huy",
    age: 59,
    gender: "Male",
    bmi: 26.8,
    history: "Long-distance truck driver. Chronic left knee load.",
    symptoms: "Localized medial tenderness, intermittent effusion.",
    painLevel: 5,
    grade: 2,
    aiConfidence: 74.8,
    lastVisit: daysAgo(5),
    status: "flagged",
    modality: "mri",
    scans: [{ id: "SCN-4621-01", modality: "mri", date: daysAgo(5), view: "Sagittal", region: "Left Knee", grade: 2, aiConfidence: 74.8, modelUsed: "MACS-Net + DeiT-S", artifactRemoval: { applied: true, method: "MACS-Net", dataset: "KMAR-50K", qualityScore: 80 }, preprocessing: ["Artifact Removal (MACS-Net)", "Denoise", "Normalization"] }],
    timeline: [
      { date: daysAgo(5), type: "note", summary: "Flagged: Mild motion artifact; confirm Grade 2 manually." },
      { date: daysAgo(5), type: "diagnosis", summary: "AI Classification: Grade 2 OA (74.8%)", grade: 2, confidence: 74.8 },
    ],
    report: makeReport({
      id: "PT-4621",
      aiGrade: 2,
      confidence: 74.8,
      modality: "mri",
      view: "Sagittal",
      region: "Left Knee",
      modelUsed: "MACS-Net + DeiT-S",
      confirmed: false,
      days: 5,
      version: 1,
    }),
  },
  // 16 — G4 confirmed override + accepted note
  {
    id: "PT-4733",
    name: "Đỗ Thị Ngọc Bích",
    age: 64,
    gender: "Female",
    bmi: 28.7,
    history: "Bilateral knee OA, right worse than left. Using walking cane.",
    symptoms: "Severe pain climbing stairs, joint line tenderness.",
    painLevel: 8,
    grade: 4,
    aiConfidence: 91.9,
    lastVisit: daysAgo(0),
    status: "confirmed",
    modality: "mri",
    scans: [
      { id: "SCN-4733-01", modality: "mri", date: daysAgo(0), view: "Sagittal", region: "Right Knee", grade: 4, aiConfidence: 91.9, modelUsed: "MACS-Net + DeiT-S", artifactRemoval: { applied: true, method: "MACS-Net", dataset: "KMAR-50K", qualityScore: 94 }, preprocessing: ["Artifact Removal (MACS-Net)", "Normalization"] },
      { id: "SCN-4733-02", modality: "xray", date: daysAgo(92), view: "AP", region: "Right Knee", grade: 3, aiConfidence: 88.2, modelUsed: "ConvNeXt-Tiny + Swin-Tiny", preprocessing: ["CLAHE", "Normalization"] },
    ],
    timeline: [
      { date: daysAgo(0), type: "report", summary: "Report v2: Grade 4 OA (91.9%) — doctor override", grade: 4, confidence: 91.9 },
      { date: daysAgo(0), type: "diagnosis", summary: "AI Classification: Grade 3 OA (91.9%)", grade: 3, confidence: 91.9 },
      { date: daysAgo(92), type: "diagnosis", summary: "AI Classification: Grade 3 OA (88.2%)", grade: 3, confidence: 88.2 },
    ],
    report: makeReport({
      id: "PT-4733",
      aiGrade: 3,
      finalGrade: 4,
      confidence: 91.9,
      modality: "mri",
      view: "Sagittal",
      region: "Right Knee",
      modelUsed: "MACS-Net + DeiT-S",
      confirmed: true,
      override: true,
      overrideNotes: "Complete joint space collapse seen on weight-bearing correlation.",
      days: 0,
      version: 2,
      clinicalNotes: [
        makeNote({
          id: "note-4733-mri",
          modality: "mri",
          status: "accepted",
          grade: 4,
          days: 0,
          groundingScore: 0.94,
          text: "Diffuse full-thickness cartilage loss and subchondral cyst formation align with KL Grade 4 disease. Refer to orthopedic surgery while maintaining assistive mobility support.",
          nextSteps: [
            "Schedule orthopedic consultation for arthroplasty eligibility.",
            "Continue cane use on contralateral side to offload medial compartment.",
          ],
          citations: [CITATIONS.nice, CITATIONS.oarsi],
        }),
      ],
    }),
  },
  // 17 — G1 analyzed
  {
    id: "PT-4850",
    name: "Mai Tuấn Kiệt",
    age: 50,
    gender: "Male",
    bmi: 25.3,
    history: "Former amateur soccer player. Mild patellofemoral symptoms.",
    symptoms: "Occasional dull ache after running 5 km.",
    painLevel: 3,
    grade: 1,
    aiConfidence: 86.2,
    lastVisit: daysAgo(30),
    status: "analyzed",
    modality: "xray",
    scans: [{ id: "SCN-4850-01", modality: "xray", date: daysAgo(30), view: "Lateral", region: "Right Knee", grade: 1, aiConfidence: 86.2, modelUsed: "EfficientNet-B3", preprocessing: ["CLAHE", "Denoise", "Normalization"] }],
    timeline: [
      { date: daysAgo(30), type: "diagnosis", summary: "AI Classification: Grade 1 OA (86.2%) — pending review", grade: 1, confidence: 86.2 },
      { date: daysAgo(30), type: "scan", summary: "Right knee lateral X-ray uploaded" },
    ],
    report: makeReport({
      id: "PT-4850",
      aiGrade: 1,
      confidence: 86.2,
      modality: "xray",
      view: "Lateral",
      region: "Right Knee",
      modelUsed: "EfficientNet-B3",
      confirmed: false,
      days: 30,
      version: 1,
    }),
  },
  // 18 — pending
  {
    id: "PT-4962",
    name: "Cao Thị Bích Trâm",
    age: 57,
    gender: "Female",
    bmi: 26.0,
    history: "Mild hypothyroidism. No prior joint surgery.",
    symptoms: "Morning knee stiffness improving with warm-up.",
    painLevel: 4,
    grade: null,
    aiConfidence: null,
    lastVisit: daysAgo(4),
    status: "pending",
    modality: "mri",
    scans: [{ id: "SCN-4962-01", modality: "mri", date: daysAgo(4), view: "Sagittal", region: "Left Knee", grade: null, aiConfidence: null, modelUsed: "Pending", preprocessing: [] }],
    timeline: [{ date: daysAgo(4), type: "scan", summary: "Left knee MRI uploaded. Awaiting MACS-Net + DeiT-S pipeline." }],
    report: null,
  },
  // 19 — G3 confirmed override + discordant fusion + accepted note
  {
    id: "PT-5014",
    name: "Nguyễn Minh Tuấn",
    age: 62,
    gender: "Male",
    bmi: 29.5,
    history: "Former warehouse worker. Bilateral knee pain for 4 years.",
    symptoms: "Pain ascending stairs, intermittent catching sensation.",
    painLevel: 7,
    grade: 3,
    aiConfidence: 90.4,
    lastVisit: daysAgo(3),
    status: "confirmed",
    modality: "xray",
    scans: [
      { id: "SCN-5014-01", modality: "xray", date: daysAgo(3), view: "AP", region: "Right Knee", grade: 3, aiConfidence: 90.4, modelUsed: "DenseNet201 + ResNet50 + VGG19-BN", preprocessing: ["CLAHE", "Denoise", "Normalization"] },
      { id: "SCN-5014-02", modality: "mri", date: daysAgo(6), view: "Sagittal", region: "Right Knee", grade: 1, aiConfidence: 83.6, modelUsed: "MACS-Net + DeiT-S", artifactRemoval: { applied: true, method: "MACS-Net", dataset: "KMAR-50K", qualityScore: 89 }, preprocessing: ["Artifact Removal (MACS-Net)", "Normalization"] },
    ],
    timeline: [
      { date: daysAgo(3), type: "report", summary: "Report v2: Grade 3 OA (90.4%) — doctor override", grade: 3, confidence: 90.4 },
      { date: daysAgo(6), type: "scan", summary: "Right knee MRI uploaded for dual-modality comparison" },
      { date: daysAgo(155), type: "diagnosis", summary: "AI Classification: Grade 2 OA (83.2%)", grade: 2, confidence: 83.2 },
    ],
    report: makeReport({
      id: "PT-5014",
      aiGrade: 2,
      finalGrade: 3,
      confidence: 90.4,
      modality: "xray",
      view: "AP",
      region: "Right Knee",
      modelUsed: "DenseNet201 + ResNet50 + VGG19-BN",
      confirmed: true,
      override: true,
      overrideNotes: "Weight-bearing X-ray confirms definite medial narrowing despite lower MRI grade estimate.",
      days: 3,
      version: 2,
      fusion: makeFusion(3, 90.4, 1, 83.6),
      clinicalNotes: [
        makeNote({
          id: "note-5014-xray",
          modality: "xray",
          status: "accepted",
          grade: 3,
          days: 3,
          groundingScore: 0.88,
          text: "Moderate medial compartment narrowing on weight-bearing AP radiograph warrants KL Grade 3 classification and structured non-surgical care.",
          nextSteps: [
            "Start low-impact cycling or aquatic exercise program.",
            "Consider intra-articular corticosteroid injection if acute flare persists.",
          ],
          citations: [CITATIONS.acr, CITATIONS.oarsi],
        }),
      ],
    }),
  },
  // 20 — G2 confirmed (worsening from G1) + concordant fusion
  {
    id: "PT-5128",
    name: "Hoàng Thị Kim Ngân",
    age: 55,
    gender: "Female",
    bmi: 26.2,
    history: "Family history of knee OA. Mild ankle sprain history.",
    symptoms: "Evening knee ache after standing at work.",
    painLevel: 4,
    grade: 2,
    aiConfidence: 91.6,
    lastVisit: daysAgo(6),
    status: "confirmed",
    modality: "mri",
    scans: [
      { id: "SCN-5128-01", modality: "mri", date: daysAgo(6), view: "Coronal", region: "Left Knee", grade: 2, aiConfidence: 91.6, modelUsed: "MACS-Net + DeiT-S", artifactRemoval: { applied: true, method: "MACS-Net", dataset: "KMAR-50K", qualityScore: 91 }, preprocessing: ["Artifact Removal (MACS-Net)", "Normalization"] },
      { id: "SCN-5128-02", modality: "xray", date: daysAgo(6), view: "AP", region: "Left Knee", grade: 2, aiConfidence: 89.8, modelUsed: "ConvNeXt-Tiny + Swin-Tiny", preprocessing: ["CLAHE", "Normalization"] },
      { id: "SCN-5128-03", modality: "xray", date: daysAgo(155), view: "AP", region: "Left Knee", grade: 1, aiConfidence: 84.9, modelUsed: "DenseNet201 + ResNet50 + VGG19-BN", preprocessing: ["CLAHE"] },
    ],
    timeline: [
      { date: daysAgo(6), type: "report", summary: "Report v2: Grade 2 OA (91.6%) — confirmed", grade: 2, confidence: 91.6 },
      { date: daysAgo(155), type: "report", summary: "Report v1: Grade 1 OA (84.9%) — confirmed", grade: 1, confidence: 84.9 },
    ],
    report: makeReport({
      id: "PT-5128",
      aiGrade: 2,
      confidence: 91.6,
      modality: "mri",
      view: "Coronal",
      region: "Left Knee",
      modelUsed: "MACS-Net + DeiT-S",
      confirmed: true,
      days: 6,
      version: 2,
      fusion: makeFusion(2, 89.8, 2, 91.6),
    }),
  },
  // 21 — G0 confirmed
  {
    id: "PT-5240",
    name: "Đinh Quang Minh",
    age: 36,
    gender: "Male",
    bmi: 22.9,
    history: "Pre-employment musculoskeletal screening.",
    symptoms: "No pain or stiffness.",
    painLevel: 0,
    grade: 0,
    aiConfidence: 97.1,
    lastVisit: daysAgo(5),
    status: "confirmed",
    modality: "xray",
    scans: [{ id: "SCN-5240-01", modality: "xray", date: daysAgo(5), view: "AP", region: "Bilateral Knee", grade: 0, aiConfidence: 97.1, modelUsed: "ConvNeXt-Tiny + Swin-Tiny", preprocessing: ["CLAHE", "Normalization"] }],
    timeline: [
      { date: daysAgo(5), type: "report", summary: "Report v1: Grade 0 OA (97.1%) — confirmed", grade: 0, confidence: 97.1 },
      { date: daysAgo(5), type: "diagnosis", summary: "AI Classification: Grade 0 OA (97.1%)", grade: 0, confidence: 97.1 },
    ],
    report: makeReport({
      id: "PT-5240",
      aiGrade: 0,
      confidence: 97.1,
      modality: "xray",
      view: "AP",
      region: "Bilateral Knee",
      modelUsed: "ConvNeXt-Tiny + Swin-Tiny",
      confirmed: true,
      days: 5,
      version: 1,
    }),
  },
  // 22 — G3 analyzed (stable)
  {
    id: "PT-5366",
    name: "Tạ Thị Phương Thảo",
    age: 60,
    gender: "Female",
    bmi: 27.6,
    history: "Right knee OA managed with physical therapy for 1 year.",
    symptoms: "Moderate stiffness in the morning and after sitting.",
    painLevel: 6,
    grade: 3,
    aiConfidence: 88.9,
    lastVisit: daysAgo(4),
    status: "analyzed",
    modality: "xray",
    scans: [
      { id: "SCN-5366-01", modality: "xray", date: daysAgo(4), view: "AP", region: "Right Knee", grade: 3, aiConfidence: 88.9, modelUsed: "DenseNet201 + ResNet50 + VGG19-BN", preprocessing: ["CLAHE", "Denoise", "Normalization"] },
      { id: "SCN-5366-02", modality: "xray", date: daysAgo(92), view: "AP", region: "Right Knee", grade: 3, aiConfidence: 87.4, modelUsed: "DenseNet201 + ResNet50 + VGG19-BN", preprocessing: ["CLAHE"] },
    ],
    timeline: [
      { date: daysAgo(4), type: "diagnosis", summary: "AI Classification: Grade 3 OA (88.9%) — pending review", grade: 3, confidence: 88.9 },
      { date: daysAgo(92), type: "diagnosis", summary: "AI Classification: Grade 3 OA (87.4%)", grade: 3, confidence: 87.4 },
    ],
    report: makeReport({
      id: "PT-5366",
      aiGrade: 3,
      confidence: 88.9,
      modality: "xray",
      view: "AP",
      region: "Right Knee",
      modelUsed: "DenseNet201 + ResNet50 + VGG19-BN",
      confirmed: false,
      days: 4,
      version: 1,
    }),
  },
  // 23 — G1 flagged + pending note
  {
    id: "PT-5479",
    name: "Châu Quốc Vinh",
    age: 47,
    gender: "Male",
    bmi: 24.4,
    history: "Prior medial collateral ligament sprain (2022).",
    symptoms: "Occasional medial discomfort after basketball.",
    painLevel: 3,
    grade: 1,
    aiConfidence: 77.6,
    lastVisit: daysAgo(3),
    status: "flagged",
    modality: "xray",
    scans: [{ id: "SCN-5479-01", modality: "xray", date: daysAgo(3), view: "AP", region: "Left Knee", grade: 1, aiConfidence: 77.6, modelUsed: "EfficientNet-B3", preprocessing: ["CLAHE", "Denoise", "Normalization"] }],
    timeline: [
      { date: daysAgo(3), type: "note", summary: "Flagged: Borderline G1/G2 lipping — review required." },
      { date: daysAgo(3), type: "diagnosis", summary: "AI Classification: Grade 1 OA (77.6%)", grade: 1, confidence: 77.6 },
    ],
    report: makeReport({
      id: "PT-5479",
      aiGrade: 1,
      confidence: 77.6,
      modality: "xray",
      view: "AP",
      region: "Left Knee",
      modelUsed: "EfficientNet-B3",
      confirmed: false,
      days: 3,
      version: 1,
      clinicalNotes: [
        makeNote({
          id: "note-5479-xray",
          modality: "xray",
          status: "pending",
          grade: 1,
          days: 3,
          groundingScore: 0.81,
          text: "Borderline osteophytic lipping suggests early KL Grade 1 OA. Emphasize hip/quadriceps strengthening and load modification.",
          nextSteps: ["Confirm KL grade manually before sharing note with patient."],
          citations: [CITATIONS.nice],
        }),
      ],
    }),
  },
  // 24 — G3 confirmed override (from AI G2)
  {
    id: "PT-5591",
    name: "Lương Thị Ngọc Ánh",
    age: 66,
    gender: "Female",
    bmi: 28.1,
    history: "Hypertension, mild varicose veins. Bilateral knee pain 2 years.",
    symptoms: "Joint line tenderness and pain after 15 minutes of walking.",
    painLevel: 6,
    grade: 3,
    aiConfidence: 90.8,
    lastVisit: daysAgo(2),
    status: "confirmed",
    modality: "mri",
    scans: [
      { id: "SCN-5591-01", modality: "mri", date: daysAgo(2), view: "Sagittal", region: "Left Knee", grade: 3, aiConfidence: 90.8, modelUsed: "MACS-Net + DeiT-S", artifactRemoval: { applied: true, method: "MACS-Net", dataset: "KMAR-50K", qualityScore: 92 }, preprocessing: ["Artifact Removal (MACS-Net)", "Normalization"] },
      { id: "SCN-5591-02", modality: "xray", date: daysAgo(124), view: "AP", region: "Left Knee", grade: 2, aiConfidence: 86.1, modelUsed: "ConvNeXt-Tiny + Swin-Tiny", preprocessing: ["CLAHE"] },
    ],
    timeline: [
      { date: daysAgo(2), type: "report", summary: "Report v2: Grade 3 OA (90.8%) — doctor override", grade: 3, confidence: 90.8 },
      { date: daysAgo(124), type: "diagnosis", summary: "AI Classification: Grade 2 OA (86.1%)", grade: 2, confidence: 86.1 },
    ],
    report: makeReport({
      id: "PT-5591",
      aiGrade: 2,
      finalGrade: 3,
      confidence: 90.8,
      modality: "mri",
      view: "Sagittal",
      region: "Left Knee",
      modelUsed: "MACS-Net + DeiT-S",
      confirmed: true,
      override: true,
      overrideNotes: "Subchondral cyst and meniscal extrusion warrant Grade 3 classification.",
      days: 2,
      version: 2,
    }),
  },
];

function validate(patients) {
  assert.equal(patients.length, 24, `Expected 24 patients, got ${patients.length}`);
  const ids = new Set();
  const grades = new Set();
  const noteStatuses = new Set();
  let discordantCount = 0;

  for (const p of patients) {
    assert.ok(p.id && !ids.has(p.id), `Invalid or duplicate patient id: ${p.id}`);
    ids.add(p.id);
    assert.ok(typeof p.name === "string" && p.name.trim().length > 0, `Empty name for ${p.id}`);
    assert.ok(VALID_MODALITIES.has(p.modality), `Invalid modality for ${p.id}: ${p.modality}`);
    assert.ok(VALID_STATUSES.has(p.status), `Invalid status for ${p.id}: ${p.status}`);
    assert.ok(Array.isArray(p.scans) && p.scans.length > 0, `Missing scans for ${p.id}`);
    assert.ok(Array.isArray(p.timeline) && p.timeline.length > 0, `Missing timeline for ${p.id}`);

    const g = p.report?.finalGrade ?? p.grade;
    if (g !== null) grades.add(g);
    if (p.report?.fusion?.agreement === "discordant") discordantCount++;
    for (const note of p.report?.clinicalNotes ?? []) {
      assert.ok(VALID_NOTE_STATUSES.has(note.status), `Invalid note status: ${note.status}`);
      noteStatuses.add(note.status);
    }
  }

  for (let g = 0; g <= 4; g++) {
    assert.ok(grades.has(g), `Missing KL grade ${g}`);
  }
  assert.ok(discordantCount >= 1, "Expected at least one discordant fusion record");
  for (const st of VALID_NOTE_STATUSES) {
    assert.ok(noteStatuses.has(st), `Missing clinical note status: ${st}`);
  }
}

validate(mockPatients);

if (process.argv.includes("--check")) {
  console.log(`Validated ${mockPatients.length} mock patients.`);
} else {
  writeFileSync(OUT_PATH, `${JSON.stringify(mockPatients, null, 2)}\n`, "utf8");
  console.log(`Wrote ${mockPatients.length} mock patients to ${OUT_PATH}`);
}
