import React, { useState } from "react";
import {
  ViewTab,
  HealthResponse,
  SystemConnectivity,
  BenchmarkResponse,
  AsyncResourceStatus,
} from "../types";
import {
  LayoutDashboard,
  MessageSquare,
  FileSpreadsheet,
  Info,
  Cpu,
  PanelLeftClose,
  PanelLeftOpen,
} from "lucide-react";

export interface SidebarProps {
  currentTab: ViewTab;
  onTabChange: (tab: ViewTab) => void;
  connectivity?: SystemConnectivity;
  health?: HealthResponse | null;
  benchmark?: BenchmarkResponse | null;
  benchmarkStatus?: AsyncResourceStatus;
  isExpanded?: boolean;
  onToggleExpanded?: (expanded: boolean) => void;
}

interface NavItemConfig {
  id: ViewTab;
  label: string;
  labelEn: string;
  tooltip: string;
  icon: React.ReactNode;
}

export const Sidebar: React.FC<SidebarProps> = ({
  currentTab,
  onTabChange,
  connectivity: _connectivity,
  health: _health,
  benchmark: _benchmark,
  benchmarkStatus: _benchmarkStatus,
  isExpanded: controlledExpanded,
  onToggleExpanded,
}) => {
  const [internalExpanded, setInternalExpanded] = useState<boolean>(true);
  const [isLogoHovered, setIsLogoHovered] = useState<boolean>(false);

  const isExpanded = controlledExpanded !== undefined ? controlledExpanded : internalExpanded;

  const setExpanded = (next: boolean) => {
    if (controlledExpanded === undefined) {
      setInternalExpanded(next);
    }
    onToggleExpanded?.(next);
  };

  const mainNavItems: NavItemConfig[] = [
    {
      id: "overview",
      label: "Tổng quan",
      labelEn: "Overview",
      tooltip: "Overview",
      icon: <LayoutDashboard className="w-5 h-5 shrink-0" strokeWidth={1.8} />,
    },
    {
      id: "single",
      label: "Phân tích",
      labelEn: "Analysis",
      tooltip: "Analysis",
      icon: <MessageSquare className="w-5 h-5 shrink-0" strokeWidth={1.8} />,
    },
    {
      id: "batch",
      label: "Batch",
      labelEn: "Batch",
      tooltip: "Batch",
      icon: <FileSpreadsheet className="w-5 h-5 shrink-0" />,
    },
  ];

  const notesItem: NavItemConfig = {
    id: "methodology",
    label: "Ghi chú",
    labelEn: "Notes",
    tooltip: "Notes",
    icon: <Info className="w-5 h-5 shrink-0" strokeWidth={1.8} />,
  };

  // Handle clicking empty area of the collapsed sidebar to expand
  const handleSidebarClick = () => {
    if (!isExpanded) {
      setExpanded(true);
    }
  };

  const renderNavItem = (item: NavItemConfig) => {
    const active = currentTab === item.id;
    return (
      <div key={item.id} className="relative group w-full">
        <button
          type="button"
          onClick={(e) => {
            e.stopPropagation();
            onTabChange(item.id);
          }}
          className={`w-full h-11 flex items-center rounded-lg transition-colors cursor-pointer text-left relative overflow-hidden ${
            active
              ? "bg-slate-100 text-slate-900 font-semibold border border-slate-200/80 shadow-xs"
              : "text-slate-600 hover:text-slate-900 hover:bg-slate-50"
          }`}
          aria-label={item.tooltip}
          data-testid={`nav-${item.id}`}
        >
          {/* Fixed Icon Slot (56px in a px-2 container gives exact 36px horizontal center!) */}
          <div className="w-[56px] shrink-0 flex items-center justify-center">
            <span className={active ? "text-blue-600" : "text-slate-500 group-hover:text-slate-700"}>
              {item.icon}
            </span>
          </div>

          {/* Sliding/Fading Label Container (overflow-hidden slides underneath edge) */}
          <div
            className={`overflow-hidden whitespace-nowrap transition-all duration-[260ms] ease-[cubic-bezier(0.4,0,0.2,1)] ${
              isExpanded
                ? "opacity-100 translate-x-0 max-w-[170px]"
                : "opacity-0 -translate-x-2.5 max-w-0 pointer-events-none"
            }`}
          >
            <span className="text-sm font-medium text-slate-800 pr-2 block truncate">
              {item.label}
            </span>
            <span className="sr-only">({item.labelEn})</span>
          </div>
        </button>

        {/* Tooltip to the right: ONLY visible on hover when collapsed */}
        {!isExpanded && (
          <div
            role="tooltip"
            className="pointer-events-none absolute left-[74px] top-1/2 -translate-y-1/2 px-2.5 py-1.5 bg-slate-900 text-white text-xs font-medium rounded-md shadow-lg whitespace-nowrap z-50 opacity-0 group-hover:opacity-100 transition-opacity duration-150 flex items-center gap-1.5"
          >
            <span className="font-semibold">{item.tooltip}</span>
            <span className="text-[10px] text-slate-300">({item.label})</span>
            <div className="absolute right-full top-1/2 -translate-y-1/2 border-4 border-transparent border-r-slate-900" />
          </div>
        )}
      </div>
    );
  };

  return (
    <aside
      onClick={handleSidebarClick}
      className={`fixed left-0 top-0 bottom-0 z-40 h-screen bg-white border-r border-slate-200 flex flex-col select-none sidebar-transition ${
        isExpanded ? "w-64" : "w-[72px] cursor-pointer"
      }`}
      aria-label="Thanh điều hướng"
      data-testid="app-sidebar"
      data-state={isExpanded ? "expanded" : "collapsed"}
    >
      {/* 1. TOP HEADER AREA (Logo ↔ App Name with Symmetric Cross-Fade and Slide) */}
      <div className="h-16 w-full flex items-center border-b border-slate-100 relative overflow-hidden shrink-0">
        {/* COLLAPSED TOP SLOT: Exactly 72px wide, centered Logo with cross-fade on hover */}
        <div
          className={`w-[72px] h-full flex items-center justify-center shrink-0 absolute left-0 top-0 transition-all duration-[260ms] ease-[cubic-bezier(0.4,0,0.2,1)] ${
            isExpanded ? "opacity-0 -translate-x-3 pointer-events-none" : "opacity-100 translate-x-0"
          }`}
        >
          <div
            onMouseEnter={() => setIsLogoHovered(true)}
            onMouseLeave={() => setIsLogoHovered(false)}
            onClick={(e) => {
              e.stopPropagation();
              setExpanded(true);
            }}
            className="w-[72px] h-full flex items-center justify-center cursor-pointer relative"
            role="button"
            aria-label="Expand sidebar"
            data-testid="sidebar-expand-btn"
          >
            {/* Logo when NOT hovered */}
            <div
              className={`absolute inset-0 flex items-center justify-center transition-all duration-[260ms] ease-[cubic-bezier(0.4,0,0.2,1)] ${
                isLogoHovered ? "opacity-0 scale-90 pointer-events-none" : "opacity-100 scale-100"
              }`}
            >
              <div className="w-10 h-10 rounded-xl bg-slate-900 text-white flex items-center justify-center font-bold text-sm border border-slate-800 shadow-xs">
                <Cpu className="w-5 h-5 text-blue-400" />
              </div>
            </div>

            {/* Toggle open icon when HOVERED */}
            <div
              className={`absolute inset-0 flex items-center justify-center transition-all duration-[260ms] ease-[cubic-bezier(0.4,0,0.2,1)] ${
                isLogoHovered ? "opacity-100 scale-100" : "opacity-0 scale-90 pointer-events-none"
              }`}
            >
              <div className="w-10 h-10 rounded-xl bg-blue-50 text-blue-600 flex items-center justify-center border border-blue-200 shadow-xs">
                <PanelLeftOpen className="w-5 h-5 text-blue-600" strokeWidth={1.8} />
              </div>
            </div>
          </div>
        </div>

        {/* EXPANDED TOP HEADER: Full App Name + Collapse Button (NO standalone logo) */}
        <div
          className={`w-64 h-full flex items-center justify-between px-4 transition-all duration-[260ms] ease-[cubic-bezier(0.4,0,0.2,1)] ${
            isExpanded ? "opacity-100 translate-x-0" : "opacity-0 -translate-x-3 pointer-events-none"
          }`}
        >
          <div className="min-w-0 flex-1 pr-2 overflow-hidden whitespace-nowrap">
            <div className="flex items-center gap-1.5 min-w-0">
              <span className="font-bold text-slate-900 tracking-tight text-base truncate">
                PhoBERT <span className="text-blue-600 font-semibold">SocialIntel</span>
              </span>
              <span className="px-1.5 py-0.5 rounded text-[10px] font-mono font-medium bg-slate-100 text-slate-700 border border-slate-200 shrink-0">
                v2.0
              </span>
            </div>
            <p className="text-[11px] text-slate-500 truncate mt-0.5">
              Vietnamese Social Intelligence
            </p>
          </div>
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              setExpanded(false);
            }}
            className="p-1.5 rounded-lg text-slate-400 hover:text-slate-700 hover:bg-slate-100 transition cursor-pointer shrink-0"
            title="Thu gọn thanh điều hướng (Collapse sidebar)"
            aria-label="Collapse sidebar"
            data-testid="sidebar-collapse-btn"
          >
            <PanelLeftClose className="w-5 h-5" strokeWidth={1.8} />
          </button>
        </div>
      </div>

      {/* 2. MAIN NAVIGATION ITEMS (Top / Main Navigation: Tổng quan, Phân tích, Batch) */}
      <nav className="flex-1 py-3 space-y-1.5 px-2 overflow-visible" aria-label="Điều hướng chính">
        {mainNavItems.map(renderNavItem)}
      </nav>

      {/* 2b. BOTTOM UTILITY ITEM (Ghi chú / Notes pinned to bottom) */}
      <div className="p-2 border-t border-slate-100 overflow-visible shrink-0" aria-label="Điều hướng tiện ích">
        {renderNavItem(notesItem)}
      </div>
    </aside>
  );
};

export default Sidebar;
