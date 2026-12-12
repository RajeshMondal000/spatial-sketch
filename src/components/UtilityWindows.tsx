import { useRef, useState, type PointerEvent as ReactPointerEvent, type ReactNode } from "react";

export function Metric({
  label,
  value,
  description,
}: {
  label: string;
  value: string;
  description?: string;
}) {
  return (
    <div className="metric-card">
      <span className="metric-label">{label}</span>
      <strong className="metric-value">{value}</strong>
      {description && (
        <span className="metric-description">{description}</span>
      )}
    </div>
  );
}


interface FloatingWindowRect {
  left: number;
  top: number;
  width: number;
  height: number;
}

interface FloatingWindowProps {
  title: string;
  visible: boolean;
  onClose: () => void;
  children: ReactNode;
  defaultWidth: number;
  defaultHeight: number;
  placement?: "top-right" | "bottom-right";
  className?: string;
  /** Settings panel is open: keep the window left of it. */
  dockOpen?: boolean;
}

export function FloatingWindow({
  title,
  visible,
  onClose,
  children,
  defaultWidth,
  defaultHeight,
  placement = "top-right",
  className,
  dockOpen = false,
}: FloatingWindowProps) {
  const [rect, setRect] = useState<FloatingWindowRect>(() => {
    const viewportWidth = typeof window === "undefined" ? 1440 : window.innerWidth;
    const viewportHeight = typeof window === "undefined" ? 900 : window.innerHeight;
    const width = Math.min(defaultWidth, Math.max(300, viewportWidth - 24));
    const height = Math.min(defaultHeight, Math.max(220, viewportHeight - 100));

    return {
      left: Math.max(12, viewportWidth - width - 22),
      top: placement === "bottom-right"
        ? Math.max(78, viewportHeight - height - 22)
        : 84,
      width,
      height,
    };
  });

  const [zIndex, setZIndex] = useState(70);
  const [pointerActionActive, setPointerActionActive] = useState(false);
  const pointerSessionRef = useRef<{
    mode: "drag" | "resize";
    pointerId: number;
    startX: number;
    startY: number;
    startRect: FloatingWindowRect;
  } | null>(null);

  const beginPointerAction = (
    mode: "drag" | "resize",
    event: ReactPointerEvent<HTMLDivElement>,
  ) => {
    if (event.button !== 0) return;
    event.preventDefault();
    event.stopPropagation();
    event.currentTarget.setPointerCapture(event.pointerId);
    pointerSessionRef.current = {
      mode,
      pointerId: event.pointerId,
      startX: event.clientX,
      startY: event.clientY,
      startRect: rect,
    };
    setPointerActionActive(true);
  };

  const handlePointerMove = (event: ReactPointerEvent<HTMLElement>) => {
    const session = pointerSessionRef.current;
    if (!session || session.pointerId !== event.pointerId) return;

    const dx = event.clientX - session.startX;
    const dy = event.clientY - session.startY;

    if (session.mode === "drag") {
      setRect((current) => ({
        ...current,
        left: Math.max(
          8,
          Math.min(window.innerWidth - current.width - 8, session.startRect.left + dx),
        ),
        top: Math.max(
          72,
          Math.min(window.innerHeight - current.height - 8, session.startRect.top + dy),
        ),
      }));
      return;
    }

    setRect((current) => ({
      ...current,
      width: Math.max(
        300,
        Math.min(window.innerWidth - current.left - 8, session.startRect.width + dx),
      ),
      height: Math.max(
        220,
        Math.min(window.innerHeight - current.top - 8, session.startRect.height + dy),
      ),
    }));
  };

  const finishPointerAction = (event: ReactPointerEvent<HTMLElement>) => {
    if (pointerSessionRef.current?.pointerId === event.pointerId) {
      pointerSessionRef.current = null;
      setPointerActionActive(false);
    }
  };

  return (
    <section
      className={className}
      aria-hidden={!visible}
      onPointerDown={() => setZIndex((current) => Math.min(current + 1, 110))}
      onPointerMove={handlePointerMove}
      onPointerUp={finishPointerAction}
      onPointerCancel={finishPointerAction}
      style={{
        display: visible ? "flex" : "none",
        position: "fixed",
        left: dockOpen
          ? `max(8px, min(${rect.left}px, calc(100vw - var(--settings-width) - ${rect.width + 8}px)))`
          : rect.left,
        top: rect.top,
        width: dockOpen ? `min(${rect.width}px, calc(100vw - var(--settings-width) - 16px))` : rect.width,
        transition: pointerActionActive ? "none" : "left 260ms ease, width 260ms ease",
        height: rect.height,
        minWidth: 300,
        minHeight: 220,
        zIndex,
        flexDirection: "column",
        overflow: "hidden",
        boxSizing: "border-box",
        border: "1px solid rgba(125, 211, 252, 0.32)",
        borderRadius: 14,
        background: "rgba(9, 15, 27, 0.97)",
        boxShadow: "0 22px 70px rgba(0,0,0,0.55)",
        backdropFilter: "blur(18px)",
      }}
    >
      <div
        onPointerDown={(event) => beginPointerAction("drag", event)}
        style={{
          height: 38,
          minHeight: 38,
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 12,
          padding: "0 10px 0 14px",
          background: "rgba(20, 33, 51, 0.98)",
          borderBottom: "1px solid #26384f",
          cursor: "grab",
          touchAction: "none",
          userSelect: "none",
        }}
      >
        <span style={{ color: "#dcecff", fontSize: 11, fontWeight: 750, letterSpacing: 0.5 }}>
          {title}
        </span>
        <button
          type="button"
          aria-label={`Close ${title}`}
          onPointerDown={(event) => event.stopPropagation()}
          onClick={(event) => {
            event.stopPropagation();
            onClose();
          }}
          style={{
            width: 26,
            height: 26,
            border: "1px solid #40516a",
            borderRadius: 7,
            background: "#1a2a40",
            color: "#dbeafe",
            cursor: "pointer",
            fontSize: 17,
            lineHeight: "20px",
          }}
        >
          ×
        </button>
      </div>

      <div
        style={{
          position: "relative",
          display: "flex",
          flex: "1 1 auto",
          minWidth: 0,
          minHeight: 0,
          overflow: "hidden",
        }}
      >
        {children}
      </div>

      <div
        aria-label="Resize floating window"
        title="Drag to resize"
        onPointerDown={(event) => beginPointerAction("resize", event)}
        style={{
          position: "absolute",
          right: 2,
          bottom: 2,
          width: 18,
          height: 18,
          zIndex: 5,
          cursor: "nwse-resize",
          touchAction: "none",
          background: "linear-gradient(135deg, transparent 45%, #7dd3fc 46%, #7dd3fc 53%, transparent 54%, transparent 65%, #7dd3fc 66%, #7dd3fc 73%, transparent 74%)",
          opacity: 0.8,
        }}
      />
    </section>
  );
}

