/**
 * Detects whether the UI is running as the standalone Desktop app or Web app.
 * Desktop launchers open `http://localhost:8080/?mode=desktop` in `--app` mode.
 */

const SESSION_KEY = "kneexpert_app_mode";

export type AppMode = "desktop" | "web";

export function getAppMode(): AppMode {
  if (typeof window === "undefined") return "web";

  const params = new URLSearchParams(window.location.search);
  const queryMode = params.get("mode");
  if (queryMode === "desktop" || queryMode === "web") {
    try {
      sessionStorage.setItem(SESSION_KEY, queryMode);
    } catch {
      // ignore storage errors
    }
    return queryMode;
  }

  try {
    const saved = sessionStorage.getItem(SESSION_KEY);
    if (saved === "desktop" || saved === "web") return saved;
  } catch {
    // ignore storage errors
  }

  if (import.meta.env.VITE_APP_MODE === "desktop") return "desktop";
  if (window.matchMedia?.("(display-mode: standalone)").matches) return "desktop";
  return "web";
}
