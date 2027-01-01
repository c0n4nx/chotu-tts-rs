import { useCallback, useEffect, useState } from "react";
import { AppPreferencesProvider } from "./i18n";
import { LandingPage } from "./pages/LandingPage";
import { StudioShell } from "./pages/StudioShell";

function readHashRoute(): string {
  const raw = window.location.hash.replace(/^#/, "");
  if (!raw || raw === "/") return "/";
  return raw.startsWith("/") ? raw : `/${raw}`;
}

function RouterView() {
  const [route, setRoute] = useState<string>(readHashRoute);

  const navigate = useCallback((next: string) => {
    const normalized = next.startsWith("/") ? next : `/${next}`;
    window.location.hash = normalized === "/" ? "" : `#${normalized}`;
    setRoute(normalized);
    window.scrollTo({ top: 0, behavior: "instant" as ScrollBehavior });
  }, []);

  useEffect(() => {
    const onHashChange = () => setRoute(readHashRoute());
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  if (route === "/studio" || route.startsWith("/studio/")) {
    const subRoute = route.replace(/^\/studio\/?/, "");
    return <StudioShell subRoute={subRoute} onNavigate={navigate} />;
  }

  return <LandingPage onNavigate={navigate} />;
}

export function App() {
  return (
    <AppPreferencesProvider>
      <RouterView />
    </AppPreferencesProvider>
  );
}
