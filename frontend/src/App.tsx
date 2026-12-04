import React, { useState, useEffect, useCallback } from "react";
import {
  ViewTab,
  HealthResponse,
  ModelInfoResponse,
  BenchmarkResponse,
  BatchPredictResponse,
  SystemConnectivity,
  AsyncResourceStatus,
} from "./types";
import { getHealth, getModelInfo, getBenchmark } from "./api/client";
import { Sidebar } from "./components/Sidebar";
import { ModelStatusBanner } from "./components/ModelStatusBanner";
import { OverviewView } from "./views/OverviewView";
import { SingleAnalysisView } from "./views/SingleAnalysisView";
import { MethodologyView } from "./views/MethodologyView";

const BatchAnalysisView = React.lazy(() =>
  import("./views/BatchAnalysisView").then(({ BatchAnalysisView }) => ({ default: BatchAnalysisView }))
);
const AnalyticsView = React.lazy(() => import("./views/AnalyticsView"));

export const App: React.FC = () => {
  const getInitialTab = (): ViewTab => {
    if (typeof window !== "undefined") {
      const params = new URLSearchParams(window.location.search);
      const tabParam = params.get("tab") as ViewTab;
      if (tabParam && ["overview", "single", "batch", "analytics", "methodology"].includes(tabParam)) {
        return tabParam;
      }
      const hash = window.location.hash.replace("#", "") as ViewTab;
      if (hash && ["overview", "single", "batch", "analytics", "methodology"].includes(hash)) {
        return hash;
      }
    }
    return "overview";
  };

  const [currentTab, setCurrentTab] = useState<ViewTab>(getInitialTab);
  const [connectivity, setConnectivity] = useState<SystemConnectivity>("loading");
  const [benchmarkStatus, setBenchmarkStatus] = useState<AsyncResourceStatus>("loading");
  const [modelInfoStatus, setModelInfoStatus] = useState<AsyncResourceStatus>("loading");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);
  const [benchmark, setBenchmark] = useState<BenchmarkResponse | null>(null);
  const [batchData, setBatchData] = useState<BatchPredictResponse | null>(null);

  // Initialize sidebar collapsed on smaller screens (<1024px), expanded on desktop
  const [isSidebarExpanded, setIsSidebarExpanded] = useState<boolean>(() => {
    if (typeof window !== "undefined") {
      return window.innerWidth >= 1024;
    }
    return true;
  });

  const handleTabChange = (tab: ViewTab) => {
    setCurrentTab(tab);
    if (typeof window !== "undefined") {
      const url = new URL(window.location.href);
      url.searchParams.set("tab", tab);
      window.history.replaceState(null, "", url.toString());
    }
  };

  const fetchSystemData = useCallback(async () => {
    setConnectivity("loading");
    setBenchmarkStatus("loading");
    setModelInfoStatus("loading");
    try {
      const [healthData, modelData, benchmarkData] = await Promise.allSettled([
        getHealth(),
        getModelInfo(),
        getBenchmark(),
      ]);

      if (healthData.status === "fulfilled") {
        setHealth(healthData.value);
        if (healthData.value.model_available) {
          setConnectivity("ready");
        } else {
          setConnectivity("checkpoint_missing");
        }
      } else {
        setHealth(null);
        setConnectivity("backend_unreachable");
      }

      if (modelData.status === "fulfilled") {
        setModelInfo(modelData.value);
        setModelInfoStatus("success");
      } else {
        setModelInfo(null);
        setModelInfoStatus("error");
      }

      if (benchmarkData.status === "fulfilled") {
        setBenchmark(benchmarkData.value);
        setBenchmarkStatus("success");
      } else {
        setBenchmark(null);
        setBenchmarkStatus("error");
      }
    } catch (err) {
      console.error("Lỗi khi nạp dữ liệu hệ thống:", err);
      setHealth(null);
      setConnectivity("backend_unreachable");
      setModelInfo(null);
      setModelInfoStatus("error");
      setBenchmark(null);
      setBenchmarkStatus("error");
    }
  }, []);

  useEffect(() => {
    fetchSystemData();
  }, [fetchSystemData]);

  return (
    <div className="min-h-screen bg-slate-50 flex font-sans selection:bg-blue-600 selection:text-white w-full max-w-full min-w-0 overflow-x-hidden relative">
      {/* Collapsible Left Sidebar */}
      <Sidebar
        currentTab={currentTab}
        onTabChange={handleTabChange}
        connectivity={connectivity}
        health={health}
        benchmark={benchmark}
        benchmarkStatus={benchmarkStatus}
        isExpanded={isSidebarExpanded}
        onToggleExpanded={setIsSidebarExpanded}
      />

      {/* Main Content Column with dynamic left margin matching sidebar */}
      <div
        className={`flex-1 flex flex-col min-h-screen sidebar-margin-transition min-w-0 max-w-full overflow-x-hidden ${
          isSidebarExpanded ? "ml-64" : "ml-[72px]"
        }`}
      >
        {/* Warning banner when checkpoint or backend is offline */}
        <div className="max-w-6xl w-full mx-auto px-4 sm:px-6 lg:px-8 pt-4 min-w-0">
          <ModelStatusBanner
            connectivity={connectivity}
            health={health}
            onRetry={fetchSystemData}
          />
        </div>

        {/* Main Content Area */}
        <main className="flex-1 max-w-6xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-5 sm:py-7 min-w-0">
          {currentTab === "overview" && (
            <OverviewView
              onNavigate={handleTabChange}
              benchmark={benchmark}
              benchmarkStatus={benchmarkStatus}
              health={health}
              connectivity={connectivity}
            />
          )}

          {currentTab === "single" && <SingleAnalysisView />}

          {currentTab === "batch" && (
            <React.Suspense fallback={<p role="status">Đang tải phân tích lô…</p>}>
              <BatchAnalysisView batchData={batchData} onBatchUpdate={setBatchData} onNavigate={handleTabChange} />
            </React.Suspense>
          )}

          {currentTab === "analytics" && (
            <React.Suspense fallback={<p role="status">Đang tải phân tích…</p>}>
              <AnalyticsView batchData={batchData} onNavigate={handleTabChange} />
            </React.Suspense>
          )}

          {currentTab === "methodology" && (
            <MethodologyView
              benchmark={benchmark}
              benchmarkStatus={benchmarkStatus}
              modelInfo={modelInfo}
              modelInfoStatus={modelInfoStatus}
              connectivity={connectivity}
            />
          )}
        </main>

        {/* Clean Footer */}
        <footer className="border-t border-slate-200 bg-white py-4 text-xs text-slate-500 w-full max-w-full min-w-0 mt-auto">
          <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 flex items-center justify-center min-w-0">
            <div className="flex items-center gap-2 text-center min-w-0">
              <a
                href="https://github.com/SCuong/phobert-vietnamese-comment-classifier"
                target="_blank"
                rel="noopener noreferrer"
                className="text-slate-500 hover:text-slate-900 transition-colors p-1 rounded-md hover:bg-slate-100 flex items-center justify-center shrink-0"
                aria-label="GitHub Repository"
                title="GitHub Repository"
              >
                <svg
                  className="w-4 h-4"
                  viewBox="0 0 24 24"
                  fill="currentColor"
                  aria-hidden="true"
                >
                  <path
                    fillRule="evenodd"
                    clipRule="evenodd"
                    d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.53 1.032 1.53 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0112 6.844c.85.004 1.705.115 2.504.337 1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.019 10.019 0 0022 12.017C22 6.484 17.522 2 12 2z"
                  />
                </svg>
              </a>
              <span className="font-semibold text-slate-800">
                Vietnamese Social Media Comment Classification
              </span>
            </div>
          </div>
        </footer>
      </div>
    </div>
  );
};

export default App;
