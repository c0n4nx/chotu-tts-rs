import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";

export type Lang = "en" | "zh";
export type Theme = "light" | "dark";

export interface LocalizedText {
  readonly en: string;
  readonly zh: string;
}

export function pick(text: LocalizedText, lang: Lang): string {
  return lang === "zh" ? text.zh : text.en;
}

const STORAGE_LANG = "tensa_zoo_lang_v1";
const STORAGE_THEME = "tensa_zoo_theme_v1";

function detectInitialLang(): Lang {
  try {
    const p = new URLSearchParams(window.location.search).get("lang");
    if (p === "zh" || p === "zh-CN") return "zh";
    if (p === "en") return "en";
    const stored = localStorage.getItem(STORAGE_LANG);
    if (stored === "zh" || stored === "en") return stored;
    if (navigator.language.toLowerCase().startsWith("zh")) return "zh";
  } catch {}
  return "en";
}

function detectInitialTheme(): Theme {
  try {
    const p = new URLSearchParams(window.location.search).get("theme");
    if (p === "dark" || p === "light") return p;
    const stored = localStorage.getItem(STORAGE_THEME);
    if (stored === "dark" || stored === "light") return stored;
  } catch {}
  return document.documentElement.classList.contains("dark") ? "dark" : "light";
}

interface AppPreferencesContextValue {
  lang: Lang;
  theme: Theme;
  setLang: (lang: Lang) => void;
  toggleLang: () => void;
  setTheme: (theme: Theme) => void;
  toggleTheme: () => void;
  t: (text: LocalizedText) => string;
}

const AppPreferencesContext = createContext<AppPreferencesContextValue | null>(null);

export function AppPreferencesProvider({ children }: { children: ReactNode }) {
  const [lang, setLangState] = useState<Lang>(detectInitialLang);
  const [theme, setThemeState] = useState<Theme>(detectInitialTheme);

  const setLang = useCallback((next: Lang) => {
    setLangState(next);
    try {
      localStorage.setItem(STORAGE_LANG, next);
    } catch {}
    document.documentElement.lang = next === "zh" ? "zh-CN" : "en";
  }, []);

  const toggleLang = useCallback(() => {
    setLang(lang === "zh" ? "en" : "zh");
  }, [lang, setLang]);

  const setTheme = useCallback((next: Theme) => {
    setThemeState(next);
    try {
      localStorage.setItem(STORAGE_THEME, next);
    } catch {}
    document.documentElement.classList.toggle("dark", next === "dark");
  }, []);

  const toggleTheme = useCallback(() => {
    setTheme(theme === "dark" ? "light" : "dark");
  }, [theme, setTheme]);

  useEffect(() => {
    document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
  }, [lang]);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
  }, [theme]);

  const t = useCallback((text: LocalizedText) => pick(text, lang), [lang]);

  return (
    <AppPreferencesContext.Provider
      value={{ lang, theme, setLang, toggleLang, setTheme, toggleTheme, t }}
    >
      {children}
    </AppPreferencesContext.Provider>
  );
}

export function usePrefs(): AppPreferencesContextValue {
  const ctx = useContext(AppPreferencesContext);
  if (!ctx) {
    throw new Error("usePrefs must be used inside AppPreferencesProvider");
  }
  return ctx;
}
