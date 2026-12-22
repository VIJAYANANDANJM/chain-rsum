import { Component, type ErrorInfo, type ReactNode } from "react";

/** Shows a friendly screen instead of a blank page if a component crashes. */
export class ErrorBoundary extends Component<{ children: ReactNode }, { error: Error | null }> {
  state = { error: null as Error | null };

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("UI error:", error, info.componentStack);
  }

  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div className="flex h-full items-center justify-center bg-bg px-6 text-fg">
        <div className="max-w-md rounded-2xl border border-line bg-elevated p-6 text-center shadow-[var(--shadow-md)]">
          <h1 className="text-lg font-semibold">Something went wrong in the page</h1>
          <p className="mt-2 text-[14px] text-muted">
            Your chats and memory are safe on the server. Reload the page to continue.
          </p>
          <pre className="mt-4 max-h-32 overflow-auto rounded-lg border border-line bg-panel p-2 text-left font-mono text-[11px] text-muted">
            {this.state.error.message}
          </pre>
          <button
            onClick={() => window.location.reload()}
            className="mt-4 h-9 rounded-lg bg-accent px-4 text-sm font-medium text-accent-fg cursor-pointer"
          >
            Reload
          </button>
        </div>
      </div>
    );
  }
}

