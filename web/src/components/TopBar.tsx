import { useCallback, useEffect, useRef, useState } from "react";
import type { ComponentType, KeyboardEvent as ReactKeyboardEvent, SVGProps } from "react";

import type { TokenAppearance } from "../lib/tokens";
import { IconCircuit, IconDial, IconPulse } from "./Icons";

export type AppTab = "intro" | "memory" | "clock";

interface TopBarProps {
  tab: AppTab;
  onTabChange: (tab: AppTab) => void;
  appearance: TokenAppearance;
  onAppearanceChange: (next: TokenAppearance) => void;
  onOpenHelp: () => void;
  onOpenVerify: () => void;
  onOpenExport: () => void;
}

const NAV_ITEMS: Array<{
  id: AppTab;
  Icon: ComponentType<SVGProps<SVGSVGElement>>;
  label: string;
  sub: string;
  title: string;
}> = [
  {
    id: "intro",
    Icon: IconPulse,
    label: "实验一",
    sub: "为何冒出意外答案？",
    title: "实验一：为何冒出意外答案？",
  },
  {
    id: "memory",
    Icon: IconCircuit,
    label: "记忆手术",
    sub: "只关复制，保住规则",
    title: "标本 I · 记忆手术：只关复制，保住规则",
  },
  {
    id: "clock",
    Icon: IconDial,
    label: "实验二",
    sub: "满分是真懂还是背题？",
    title: "标本 II · 实验二：满分是真懂还是背题？",
  },
];

export function TopBar({
  tab,
  onTabChange,
  appearance,
  onAppearanceChange,
  onOpenHelp,
  onOpenVerify,
  onOpenExport,
}: TopBarProps) {
  const [menuOpen, setMenuOpen] = useState(false);
  const toolsRef = useRef<HTMLDivElement | null>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const menuRef = useRef<HTMLDivElement | null>(null);
  const appearanceEnabled = tab === "memory";

  const closeMenu = useCallback((returnFocus = false) => {
    setMenuOpen(false);
    if (returnFocus) triggerRef.current?.focus();
  }, []);

  // Close on outside pointerdown and Esc; restore focus to the trigger on Esc.
  useEffect(() => {
    if (!menuOpen) return;
    const onPointerDown = (ev: PointerEvent) => {
      if (toolsRef.current && !toolsRef.current.contains(ev.target as Node)) {
        closeMenu();
      }
    };
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") {
        ev.preventDefault();
        closeMenu(true);
      }
    };
    document.addEventListener("pointerdown", onPointerDown, true);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown, true);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [menuOpen, closeMenu]);

  // Move focus into the menu when it opens (standard menu-button behavior).
  useEffect(() => {
    if (!menuOpen) return;
    const raf = window.requestAnimationFrame(() => {
      const first = menuRef.current?.querySelector<HTMLButtonElement>(
        'button[role^="menuitem"]:not(:disabled)',
      );
      first?.focus();
    });
    return () => window.cancelAnimationFrame(raf);
  }, [menuOpen]);

  const onTriggerKeyDown = (ev: ReactKeyboardEvent<HTMLButtonElement>) => {
    if (ev.key === "ArrowDown" && !menuOpen) {
      ev.preventDefault();
      setMenuOpen(true);
    }
  };

  const onMenuKeyDown = (ev: ReactKeyboardEvent<HTMLDivElement>) => {
    const keys = ["ArrowDown", "ArrowUp", "Home", "End"];
    if (!keys.includes(ev.key)) return;
    const items = Array.from(
      menuRef.current?.querySelectorAll<HTMLButtonElement>('button[role^="menuitem"]:not(:disabled)') ??
        [],
    );
    if (items.length === 0) return;
    ev.preventDefault();
    const activeIndex = items.indexOf(document.activeElement as HTMLButtonElement);
    let nextIndex = 0;
    if (ev.key === "ArrowDown") nextIndex = activeIndex < 0 ? 0 : (activeIndex + 1) % items.length;
    else if (ev.key === "ArrowUp")
      nextIndex = activeIndex < 0 ? items.length - 1 : (activeIndex - 1 + items.length) % items.length;
    else if (ev.key === "Home") nextIndex = 0;
    else nextIndex = items.length - 1;
    items[nextIndex].focus();
  };

  const runAndClose = (fn: () => void) => {
    setMenuOpen(false);
    fn();
  };

  return (
    <header className="ns-topbar">
      <div className="ns-brand">
        <svg width="24" height="24" viewBox="0 0 24 24" aria-hidden="true" className="ns-brand-mark">
          <circle cx="11" cy="11" r="6.6" fill="none" stroke="#2ee6d6" strokeWidth="1.3" />
          <path
            d="M11 1.8 V7 M11 15 V20.2 M1.8 11 H7 M15 11 H20.2"
            stroke="#2ee6d6"
            strokeWidth="1.3"
          />
          <path d="M9 9 L15 15" stroke="#ff4767" strokeWidth="1.7" strokeLinecap="round" />
          <path d="M14.2 9.8 L20.6 16.2" stroke="#f5a623" strokeWidth="1.5" strokeLinecap="round" />
        </svg>
        <span className="ns-brand-name">NeuroScalpel</span>
        <span className="ns-brand-sub">两颗自训小 AI 的行为实验</span>
      </div>

      <nav className="ns-nav" aria-label="主入口导航">
        {NAV_ITEMS.map(({ id, Icon, label, sub, title }) => (
          <button
            key={id}
            type="button"
            className={`ns-nav-btn ns-nav-main${tab === id ? " is-active" : ""}`}
            aria-current={tab === id ? "page" : undefined}
            title={title}
            onClick={() => onTabChange(id)}
          >
            <span className="ns-nav-icon" aria-hidden="true">
              <Icon />
            </span>
            <span className="ns-nav-text">
              <span className="ns-nav-label">{label}</span>
              <span className="ns-nav-sub">{sub}</span>
            </span>
          </button>
        ))}
      </nav>

      <div className="ns-tools" ref={toolsRef}>
        <button
          ref={triggerRef}
          type="button"
          className={`ns-tool-trigger${menuOpen ? " is-open" : ""}`}
          aria-haspopup="menu"
          aria-expanded={menuOpen}
          aria-controls="ns-tools-menu"
          onClick={() => setMenuOpen((v) => !v)}
          onKeyDown={onTriggerKeyDown}
        >
          <span>工具</span>
          <span className="ns-tool-caret" aria-hidden="true">
            ▾
          </span>
        </button>

        {menuOpen && (
          <div
            id="ns-tools-menu"
            ref={menuRef}
            className="ns-tools-menu"
            role="menu"
            aria-label="工具菜单"
            onKeyDown={onMenuKeyDown}
          >
            <button
              type="button"
              role="menuitem"
              className="ns-menu-item"
              onClick={() => runAndClose(onOpenHelp)}
            >
              帮助 / 五步带练
            </button>
            <button
              type="button"
              role="menuitem"
              className="ns-menu-item"
              onClick={() => runAndClose(onOpenVerify)}
            >
              科研验真
            </button>
            <button
              type="button"
              role="menuitem"
              className="ns-menu-item ns-menu-export"
              onClick={() => runAndClose(onOpenExport)}
            >
              导出报告
            </button>

            <div className="ns-menu-divider" role="separator" />

            <div className="ns-menu-seg" role="group" aria-label="记忆脑图案 / 编号切换">
              <span className="ns-menu-seg-label">记忆脑显示</span>
              <div className="ns-menu-seg-btns">
                <button
                  type="button"
                  role="menuitemradio"
                  aria-checked={appearance === "pattern"}
                  className={`ns-menu-seg-btn${appearance === "pattern" ? " on" : ""}`}
                  disabled={!appearanceEnabled}
                  onClick={() => onAppearanceChange("pattern")}
                  title={appearanceEnabled ? "图案模式：彩色图案 + 中文短名" : "仅在记忆脑内启用"}
                >
                  图案
                </button>
                <button
                  type="button"
                  role="menuitemradio"
                  aria-checked={appearance === "number"}
                  className={`ns-menu-seg-btn${appearance === "number" ? " on" : ""}`}
                  disabled={!appearanceEnabled}
                  onClick={() => onAppearanceChange("number")}
                  title={appearanceEnabled ? "编号模式（#0..#31）" : "仅在记忆脑内启用"}
                >
                  编号
                </button>
              </div>
              {!appearanceEnabled && (
                <span className="ns-menu-hint">图案 / 编号切换仅在记忆脑内启用</span>
              )}
            </div>
          </div>
        )}
      </div>
    </header>
  );
}
