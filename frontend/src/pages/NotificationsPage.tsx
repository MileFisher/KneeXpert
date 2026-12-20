import { useMemo, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import {
  Bell, CheckCheck, AlertTriangle, Brain, FileText, Users,
  Clock, Search, Trash2, Settings, ArrowRight, X, Check,
} from "lucide-react";
import { useNavigate } from "react-router-dom";
import { cn } from "@/lib/utils";
import { usePatients } from "@/context/PatientContext";
import { useNotifications, type NotificationType } from "@/lib/notifications";

const typeConfig: Record<NotificationType, { icon: typeof Bell; label: string; color: string; bg: string }> = {
  alert: { icon: AlertTriangle, label: "Alert", color: "text-destructive", bg: "bg-destructive/10" },
  scan: { icon: Brain, label: "Scan", color: "text-primary", bg: "bg-primary/10" },
  report: { icon: FileText, label: "Report", color: "text-success", bg: "bg-success/10" },
  system: { icon: Settings, label: "System", color: "text-muted-foreground", bg: "bg-muted" },
  user: { icon: Users, label: "Referral", color: "text-warning", bg: "bg-warning/10" },
};

const filterOptions: { label: string; value: NotificationType | "all" }[] = [
  { label: "All", value: "all" },
  { label: "Alerts", value: "alert" },
  { label: "Scans", value: "scan" },
  { label: "Reports", value: "report" },
  { label: "System", value: "system" },
  { label: "Referrals", value: "user" },
];

export default function NotificationsPage() {
  const navigate = useNavigate();
  const { patients } = usePatients();
  const { notifications, unreadCount, markRead, markAllRead, clearRead, dismiss } = useNotifications(patients);
  const [filter, setFilter] = useState<NotificationType | "all">("all");
  const [showUnreadOnly, setShowUnreadOnly] = useState(false);
  const [search, setSearch] = useState("");

  const counts = useMemo(() => ({
    urgent: notifications.filter(n => n.type === "alert").length,
    scans: notifications.filter(n => n.type === "scan").length,
    reports: notifications.filter(n => n.type === "report").length,
  }), [notifications]);

  const filtered = useMemo(() => {
    let list = notifications;
    if (filter !== "all") list = list.filter(n => n.type === filter);
    if (showUnreadOnly) list = list.filter(n => !n.read);
    if (search.trim()) {
      const s = search.toLowerCase();
      list = list.filter(n =>
        n.title.toLowerCase().includes(s) ||
        n.message.toLowerCase().includes(s) ||
        (n.patientId ?? "").toLowerCase().includes(s),
      );
    }
    return list;
  }, [notifications, filter, showUnreadOnly, search]);

  const openReport = (id: string, patientId: string) => {
    markRead(id);
    navigate(`/reports/${patientId}`);
  };

  return (
    <div className="min-h-screen overflow-auto">
      <div className="p-4 sm:p-6 space-y-5 max-w-[1400px] mx-auto">
        {/* Header */}
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-2.5">
              <h1 className="text-xl sm:text-2xl font-semibold tracking-tight">Notifications</h1>
              {unreadCount > 0 && (
                <span className="text-xs font-medium bg-destructive/10 text-destructive px-2 py-0.5 rounded-full">
                  {unreadCount} unread
                </span>
              )}
            </div>
            <p className="text-xs text-muted-foreground mt-0.5">
              Live clinical alerts, scan updates, confirmed reports, and system activity
            </p>
          </div>
          <div className="flex items-center gap-2 self-start">
            <button
              onClick={markAllRead}
              disabled={unreadCount === 0}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg border text-xs font-medium hover:bg-muted disabled:opacity-40 disabled:pointer-events-none transition-colors"
            >
              <CheckCheck className="w-3.5 h-3.5" />Mark all read
            </button>
            <button
              onClick={clearRead}
              disabled={notifications.every(n => !n.read)}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg border text-xs font-medium hover:bg-muted disabled:opacity-40 disabled:pointer-events-none transition-colors"
            >
              <Trash2 className="w-3.5 h-3.5" />Clear read
            </button>
          </div>
        </div>

        {/* Summary Cards */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
          {[
            { label: "Unread", value: unreadCount, icon: Bell, color: "bg-primary/10", iconColor: "text-primary", onClick: () => { setFilter("all"); setShowUnreadOnly(true); } },
            { label: "Urgent Alerts", value: counts.urgent, icon: AlertTriangle, color: "bg-destructive/10", iconColor: "text-destructive", onClick: () => { setFilter("alert"); setShowUnreadOnly(false); } },
            { label: "Scans", value: counts.scans, icon: Brain, color: "bg-primary/10", iconColor: "text-primary", onClick: () => { setFilter("scan"); setShowUnreadOnly(false); } },
            { label: "Reports", value: counts.reports, icon: FileText, color: "bg-success/10", iconColor: "text-success", onClick: () => { setFilter("report"); setShowUnreadOnly(false); } },
          ].map(card => (
            <button
              key={card.label}
              onClick={card.onClick}
              className="card-clinical text-left transition-colors hover:border-primary/40"
            >
              <div className="flex items-center gap-3">
                <div className={cn("w-9 h-9 rounded-lg flex items-center justify-center", card.color)}>
                  <card.icon className={cn("w-4 h-4", card.iconColor)} />
                </div>
                <div>
                  <p className="text-xl font-semibold">{card.value}</p>
                  <p className="text-[10px] text-muted-foreground">{card.label}</p>
                </div>
              </div>
            </button>
          ))}
        </div>

        {/* Filters */}
        <div className="card-clinical !p-0 overflow-hidden">
          <div className="p-4 border-b flex flex-col md:flex-row md:items-center gap-3">
            <div className="flex items-center gap-1 overflow-x-auto">
              {filterOptions.map(f => (
                <button
                  key={f.value}
                  onClick={() => setFilter(f.value)}
                  className={cn(
                    "px-3 py-1.5 rounded-lg text-xs font-medium transition-all whitespace-nowrap",
                    filter === f.value ? "bg-primary text-primary-foreground" : "text-muted-foreground hover:bg-muted hover:text-foreground",
                  )}
                >
                  {f.label}
                </button>
              ))}
            </div>
            <div className="flex items-center gap-2 md:ml-auto">
              <button
                onClick={() => setShowUnreadOnly(v => !v)}
                className={cn(
                  "px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors whitespace-nowrap",
                  showUnreadOnly ? "bg-warning/10 text-warning border-warning/30" : "text-muted-foreground hover:bg-muted",
                )}
              >
                Unread only
              </button>
              <div className="relative flex-1 md:flex-none">
                <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-muted-foreground" />
                <input
                  placeholder="Search notifications..."
                  value={search}
                  onChange={e => setSearch(e.target.value)}
                  className="pl-9 pr-3 py-1.5 rounded-lg border bg-background text-xs w-full md:w-52 focus:outline-none focus:ring-2 focus:ring-ring/20"
                />
              </div>
            </div>
          </div>

          {/* Notification List */}
          <div className="divide-y">
            <AnimatePresence initial={false}>
              {filtered.length > 0 ? filtered.map(n => {
                const config = typeConfig[n.type];
                return (
                  <motion.div
                    key={n.id}
                    initial={{ opacity: 0, y: -4 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, height: 0 }}
                    className={cn(
                      "px-4 sm:px-5 py-4 flex flex-col sm:flex-row sm:items-center gap-3 transition-colors hover:bg-muted/40",
                      !n.read && "bg-primary/[0.03]",
                    )}
                  >
                    <div className="flex items-start gap-3 flex-1 min-w-0">
                      <div className={cn("w-9 h-9 rounded-lg flex items-center justify-center flex-shrink-0 mt-0.5", config.bg)}>
                        <config.icon className={cn("w-4 h-4", config.color)} />
                      </div>
                      <div className="flex-1 min-w-0">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className={cn("text-sm font-medium", !n.read && "text-foreground")}>{n.title}</span>
                          <span className="text-[10px] px-1.5 py-0.5 rounded bg-muted text-muted-foreground font-medium">{config.label}</span>
                          {n.urgent && <span className="text-[10px] px-1.5 py-0.5 rounded bg-destructive/10 text-destructive font-medium">Urgent</span>}
                          {!n.read && <span className="w-2 h-2 rounded-full bg-primary" title="Unread" />}
                        </div>
                        <p className="text-xs text-muted-foreground mt-1 leading-relaxed">{n.message}</p>
                        <div className="flex items-center gap-1 mt-1.5 text-[11px] text-muted-foreground/70">
                          <Clock className="w-3 h-3" />
                          <span>{n.time}</span>
                        </div>
                      </div>
                    </div>

                    <div className="flex items-center gap-2 self-end sm:self-center flex-shrink-0">
                      {n.patientId && (
                        <button
                          onClick={() => openReport(n.id, n.patientId!)}
                          className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-primary/10 text-primary text-xs font-medium hover:bg-primary/20 transition-colors"
                        >
                          Open Report<ArrowRight className="w-3 h-3" />
                        </button>
                      )}
                      {!n.read && (
                        <button
                          onClick={() => markRead(n.id)}
                          title="Mark as read"
                          className="p-1.5 rounded-lg border text-muted-foreground hover:text-foreground hover:bg-muted transition-colors"
                        >
                          <Check className="w-3.5 h-3.5" />
                        </button>
                      )}
                      <button
                        onClick={() => dismiss(n.id)}
                        title="Dismiss"
                        className="p-1.5 rounded-lg border text-muted-foreground hover:text-destructive hover:border-destructive/30 hover:bg-destructive/5 transition-colors"
                      >
                        <X className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </motion.div>
                );
              }) : (
                <div className="py-16 flex flex-col items-center gap-2 text-muted-foreground">
                  <Bell className="w-8 h-8 opacity-40" />
                  <p className="text-sm font-medium">No notifications found</p>
                  <p className="text-xs">Try clearing your filters or check back later.</p>
                </div>
              )}
            </AnimatePresence>
          </div>
        </div>
      </div>
    </div>
  );
}
