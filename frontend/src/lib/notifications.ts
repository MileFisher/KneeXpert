import { useCallback, useEffect, useMemo, useState } from "react";
import type { Patient } from "@/data/patients";

export type NotificationType = "alert" | "scan" | "report" | "system" | "user";

export interface AppNotification {
  id: string;
  type: NotificationType;
  title: string;
  message: string;
  time: string;
  read: boolean;
  urgent?: boolean;
  patientId?: string;
}

interface NotificationState {
  readIds: string[];
  dismissedIds: string[];
}

const STORAGE_KEY = "kneexpert_notifications_v1";
const CHANGE_EVENT = "kneexpert-notifications-changed";

export function loadNotificationState(): NotificationState {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return { readIds: [], dismissedIds: [] };
    const parsed = JSON.parse(raw) as Partial<NotificationState>;
    return {
      readIds: Array.isArray(parsed.readIds) ? parsed.readIds : [],
      dismissedIds: Array.isArray(parsed.dismissedIds) ? parsed.dismissedIds : [],
    };
  } catch {
    return { readIds: [], dismissedIds: [] };
  }
}

function saveNotificationState(state: NotificationState): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  } catch {
    // ignore quota errors
  }
  window.dispatchEvent(new Event(CHANGE_EVENT));
}

export function markNotificationRead(id: string): void {
  const state = loadNotificationState();
  if (state.readIds.includes(id)) return;
  saveNotificationState({ ...state, readIds: [...state.readIds, id] });
}

export function markAllNotificationsRead(ids: string[]): void {
  const state = loadNotificationState();
  const next = Array.from(new Set([...state.readIds, ...ids]));
  saveNotificationState({ ...state, readIds: next });
}

export function dismissNotifications(ids: string[]): void {
  const state = loadNotificationState();
  const next = Array.from(new Set([...state.dismissedIds, ...ids]));
  saveNotificationState({ ...state, dismissedIds: next });
}

export function buildNotifications(patients: Patient[]): AppNotification[] {
  const items: AppNotification[] = [];

  for (const p of patients) {
    const date = p.report?.updatedAt ?? p.lastVisit;
    const finalGrade = p.report?.finalGrade ?? p.grade;
    const conf = p.report?.aiConfidence ?? p.aiConfidence;

    if (p.status === "flagged" || (conf !== null && conf < 80)) {
      items.push({
        id: `alert-${p.id}`,
        type: "alert",
        title: "Flagged Case",
        message: `${p.name} (${p.id}) — Grade ${finalGrade ?? "?"} with ${conf !== null ? `${conf.toFixed(1)}%` : "low"} confidence requires review`,
        time: date,
        read: false,
        urgent: true,
        patientId: p.id,
      });
    } else if (p.report?.doctorConfirmed) {
      items.push({
        id: `report-${p.id}-v${p.report.version}`,
        type: "report",
        title: p.report.doctorOverride ? "Report Overridden & Confirmed" : "Report Confirmed",
        message: `${p.name} (${p.id}) — Report v${p.report.version} finalized at Grade ${finalGrade ?? "?"}`,
        time: date,
        read: false,
        patientId: p.id,
      });
    } else {
      items.push({
        id: `scan-${p.id}-${p.status}`,
        type: "scan",
        title: p.status === "pending" ? "Awaiting Analysis" : "Scan Ready for Review",
        message: p.status === "pending"
          ? `${p.name} (${p.id}) — ${p.modality.toUpperCase()} uploaded and queued for inference`
          : `${p.name} (${p.id}) — ${p.modality.toUpperCase()} classified as Grade ${finalGrade ?? "?"} (${conf?.toFixed(1) ?? "—"}%)`,
        time: date,
        read: false,
        patientId: p.id,
      });
    }
  }

  items.push(
    {
      id: "sys-hf-models",
      type: "system",
      title: "Model Registry Synced",
      message: "13 X-ray and 2 MRI checkpoints available for evaluation",
      time: new Date().toISOString().slice(0, 10),
      read: true,
    },
    {
      id: "user-referral-1",
      type: "user",
      title: "New Referral",
      message: "Dr. Minh Tuấn requested a second opinion on a Grade 3 knee case",
      time: new Date().toISOString().slice(0, 10),
      read: true,
    },
  );

  return items.sort((a, b) => b.time.localeCompare(a.time));
}

export function useNotifications(patients: Patient[]) {
  const [state, setState] = useState<NotificationState>(loadNotificationState);

  useEffect(() => {
    const sync = () => setState(loadNotificationState());
    window.addEventListener(CHANGE_EVENT, sync);
    window.addEventListener("storage", sync);
    return () => {
      window.removeEventListener(CHANGE_EVENT, sync);
      window.removeEventListener("storage", sync);
    };
  }, []);

  const notifications = useMemo(() => {
    const readSet = new Set(state.readIds);
    const dismissedSet = new Set(state.dismissedIds);
    return buildNotifications(patients)
      .filter(n => !dismissedSet.has(n.id))
      .map(n => ({ ...n, read: n.read || readSet.has(n.id) }));
  }, [patients, state]);

  const unreadCount = useMemo(
    () => notifications.filter(n => !n.read).length,
    [notifications],
  );

  const markRead = useCallback((id: string) => markNotificationRead(id), []);
  const markAllRead = useCallback(
    () => markAllNotificationsRead(notifications.map(n => n.id)),
    [notifications],
  );
  const clearRead = useCallback(
    () => dismissNotifications(notifications.filter(n => n.read).map(n => n.id)),
    [notifications],
  );
  const dismiss = useCallback((id: string) => dismissNotifications([id]), []);

  return { notifications, unreadCount, markRead, markAllRead, clearRead, dismiss };
}
