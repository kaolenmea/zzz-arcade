import { useEffect, useRef, useState, type ReactElement } from 'react'
import type { BackendCrash } from '@shared/protocol'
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
            <h1 className="crash-title">后台进程意外退出</h1>
            <p className="crash-meta tabular-nums" data-testid="crash-exit-code">
              退出码：{crash.exitCode !== null ? crash.exitCode : '未知'}
              {crash.signal ? `（信号 ${crash.signal}）` : ''}
            </p>
          </div>
        </div>

        <div className="crash-output">
          <div className="crash-output-bar">
            <span className="crash-output-label">错误输出</span>
            <button
              type="button"
              className="btn btn-ghost-sm crash-copy-btn"
              disabled={!stderrText}
              onClick={handleCopy}
            >
              {copied ? '已复制' : '复制输出'}
            </button>
          </div>
          <pre className="crash-stderr" data-testid="crash-stderr">
            {stderrText || '（无错误输出）'}
          </pre>
        </div>

        <div className="crash-actions">
          <button
            type="button"
            className="btn btn-primary-md"
            data-testid="relaunch-btn"
            onClick={onRelaunch}
          >
            重新启动
          </button>
          <button
            type="button"
            className="btn btn-secondary-md"
            disabled={!canOpenLogDir}
            data-testid="crash-log-dir-btn"
            onClick={onOpenLogDir}
          >
            <FolderIcon />
            <span>打开日志目录</span>
          </button>
        </div>
      </div>
    </section>
  )
}
