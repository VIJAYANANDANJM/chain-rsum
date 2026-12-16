import { useEffect, useState } from "react";
import { AuthPage } from "./components/AuthPage";
import { Shell } from "./components/Shell";
import { Spinner } from "./components/ui";
import { api } from "./lib/api";
import type { User } from "./lib/types";
import { store } from "./lib/util";

export default function App() {
  const [user, setUser] = useState<User | null | undefined>(undefined);

  useEffect(() => {
    document.documentElement.dataset.theme = store.get("theme_v2", "dark");
    api<User | null>("/auth/me").then(setUser).catch(() => setUser(null));
  }, []);

  if (user === undefined)
    return <div className="flex h-full items-center justify-center"><Spinner /></div>;
  if (user === null) return <AuthPage onAuth={setUser} />;
  return <Shell key={user.id} user={user} onLogout={() => setUser(null)} />;
}
