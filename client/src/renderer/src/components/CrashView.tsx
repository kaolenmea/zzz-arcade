import { useEffect, useRef, useState, type ReactElement } from 'react'
import type { BackendCrash } from '@shared/protocol'
import { strings } from '@renderer/language'
import { AlertTriangleIcon, FolderIcon } from './Icons'

interface CrashViewProps {
  crash: BackendCrash
  canOpenLogDir: boolean
  onOpenLogDir: () => void
  onRelaunch: () => void
}

export function CrashView({
  crash,
  canOpenLogDir,
  onOpenLogDir,
  onRelaunch
}: CrashViewProps): ReactElement {
  const [copied, setCopied] = useState(false)
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null)

  useEffect(() => {
    return () => {
      if (timerRef.current) clearTimeout(timerRef.current)
    }
  }, [])

  const stderrText = crash.stderrTail.join('\n')

  const handleCopy = (): void => {
    if (!stderrText) return
    void navigator.clipboard.writeText(stderrText).then(() => {
      setCopied(true)
      if (timerRef.current) clearTimeout(timerRef.current)
      timerRef.current = setTimeout(() => setCopied(false), 1800)
    })
  }

  return (
    <section className="crash-wrap" role="alert" data-testid="crash-view">
      <div className="card crash-card">
        <div className="crash-head">
          <span className="crash-icon">
            <AlertTriangleIcon />
          </span>
          <div className="crash-head-copy">
            <h1 className="crash-title">{strings.crashTitle}</h1>
            <p className="crash-meta tabular-nums" data-testid="crash-exit-code">
              {strings.exitCode(crash.exitCode, crash.signal)}
            </p>
          </div>
        </div>

        <div className="crash-output">
          <div className="crash-output-bar">
            <span className="crash-output-label">{strings.errorOutput}</span>
            <button
              type="button"
              className="btn btn-ghost-sm crash-copy-btn"
              disabled={!stderrText}
              onClick={handleCopy}
            >
              {copied ? strings.copied : strings.copyOutput}
            </button>
          </div>
          <pre className="crash-stderr" data-testid="crash-stderr">
            {stderrText || strings.noErrorOutput}
          </pre>
        </div>

        <div className="crash-actions">
          <button
            type="button"
            className="btn btn-primary-md"
            data-testid="relaunch-btn"
            onClick={onRelaunch}
          >
            {strings.relaunch}
          </button>
          <button
            type="button"
            className="btn btn-secondary-md"
            disabled={!canOpenLogDir}
            data-testid="crash-log-dir-btn"
            onClick={onOpenLogDir}
          >
            <FolderIcon />
            <span>{strings.openLogDir}</span>
          </button>
        </div>
      </div>
    </section>
  )
}
