import type { ReactNode } from "react";

/** Collapsible settings section, closed by default. Content stays mounted. */
export default function SettingsGroup({ title, group, children }: { title: string; group?: boolean; children: ReactNode }) {
  return (
    <details className={group ? "settings-drop settings-drop-group" : "settings-drop"}>
      <summary>{title}</summary>
      <div className="settings-drop-body">{children}</div>
    </details>
  );
}
