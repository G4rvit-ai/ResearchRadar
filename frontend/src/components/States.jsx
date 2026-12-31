import { AlertTriangle, LoaderCircle, SearchX } from "lucide-react";

export function EmptyState({ icon: Icon = SearchX, title, copy, children }) {
  return (
    <div className="empty-state">
      <div className="empty-icon">
        <Icon size={24} strokeWidth={1.7} />
      </div>
      <h3>{title}</h3>
      {copy && <p>{copy}</p>}
      {children && <div className="empty-actions">{children}</div>}
    </div>
  );
}

export function Notice({ icon: Icon, children, tone = "info" }) {
  return (
    <div className={`notice notice-${tone}`}>
      {Icon && <Icon size={16} />}
      <div>{children}</div>
    </div>
  );
}

export function ErrorBanner({ message, onRetry }) {
  return (
    <div className="error-banner" role="alert">
      <AlertTriangle size={17} />
      <div>
        <strong>Something went wrong</strong>
        <p>{message}</p>
      </div>
      {onRetry && (
        <button type="button" className="btn btn-ghost btn-sm" onClick={onRetry}>
          Retry
        </button>
      )}
    </div>
  );
}

export function SkeletonCards({ count = 3 }) {
  return (
    <div className="skeleton-list" aria-hidden="true">
      {Array.from({ length: count }).map((_, index) => (
        <div className="skeleton-card" key={index}>
          <div className="skeleton-line w-70" />
          <div className="skeleton-line w-30" />
          <div className="skeleton-line w-100" />
          <div className="skeleton-line w-90" />
          <div className="skeleton-pills">
            <span />
            <span />
            <span />
          </div>
        </div>
      ))}
    </div>
  );
}

export function LoadingScreen() {
  return (
    <div className="center-screen">
      <div className="loading-orb">
        <LoaderCircle size={26} className="spin" />
      </div>
      <h2>Warming up the radar</h2>
      <p>Loading the local paper index and topic models…</p>
    </div>
  );
}

export function SetupScreen({ message, detail }) {
  return (
    <div className="center-screen setup-screen">
      <div className="setup-mark">
        <AlertTriangle size={24} />
      </div>
      <div className="eyebrow">Local artifacts required</div>
      <h1>{message}</h1>
      <p>
        ResearchRadar runs entirely on your machine. Make sure the local API is running and the
        model artifacts are built, then reload this page.
      </p>
      {detail && <pre className="setup-detail">{detail}</pre>}
      <pre className="setup-code">
        <code>{`python -m pip install -r requirements.txt\npython scripts/build_models.py --max-documents 5000\nuvicorn api.main:app --reload`}</code>
      </pre>
      <button type="button" className="btn btn-primary" onClick={() => window.location.reload()}>
        Reload after fixing
      </button>
    </div>
  );
}
