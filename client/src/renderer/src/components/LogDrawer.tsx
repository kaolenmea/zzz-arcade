import { useEffect, useLayoutEffect, useRef, useState, type ReactElement } from 'react'
import type { LogEvent } from '@shared/protocol'
import { strings } from '@renderer/language'
import { ChevronIcon, FolderIcon } from './Icons'

interface LogDrawerProps {
  logs: readonly LogEvent[]
  canOpenLogDir: boolean
  onOpenLogDir: () => void
}

export function LogDrawer({ logs, canOpenLogDir, onOpenLogDir }: LogDrawerProps): ReactElement {
  const [expanded, setExpanded] = useState(false)
  const listRef = useRef<HTMLDivElement | null>(null)
  const stickToBottomRef = useRef(true)

  const latest = logs.length > 0 ? logs[logs.length - 1] : null

  const handleScroll = (): void => {
    const el = listRef.current
    if (!el) return
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight
    stickToBottomRef.current = distanceFromBottom <= 20
  }

  useEffect(() => {
    if (expanded) {
      stickToBottomRef.current = true
    }
  }, [expanded])

  useLayoutEffect(() => {
    if (!expanded || !stickToBottomRef.current) return
    const el = listRef.current
    if (el) {
      el.scrollTop = el.scrollHeight
    }
  }, [expanded, logs])

  return (
    <section
      className={`log-drawer${expanded ? ' is-expanded' : ''}`}
      aria-label={strings.logs}
      data-testid="log-drawer"
    >
      <div className="log-drawer-header">
        <button
          type="button"
          className="log-toggle-btn"
          aria-expanded={expanded}
          data-testid="log-toggle"
          onClick={() => setExpanded((prev) => !prev)}
        >
          <ChevronIcon expanded={expanded} />
          <span className="log-drawer-title">{strings.logs}</span>
          {expanded ? (
            <span className="log-count tabular-nums">{strings.logCount(logs.length)}</span>
          ) : (
            <span
              className={`log-preview${latest ? ` is-${latest.level}` : ' is-empty'}`}
              data-testid="log-preview"
            >
              {latest ? (
                <>
                  <span className="log-preview-time tabular-nums">{latest.time}</span>
                  <span className="log-preview-msg">{latest.message}</span>
                </>
              ) : (
                strings.noLogPreview
              )}
            </span>
          )}
        </button>

        <button
          type="button"
          className="btn btn-ghost-sm"
          disabled={!canOpenLogDir}
          data-testid="open-log-dir-btn"
          onClick={onOpenLogDir}
        >
          <FolderIcon />
          <span>{strings.openLogDir}</span>
        </button>
      </div>

      {expanded && (
        <div
          ref={listRef}
          className="log-list"
          role="log"
          aria-live="off"
          data-testid="log-list"
          onScroll={handleScroll}
        >
          {logs.length === 0 ? (
            <div className="log-empty">{strings.noLogs}</div>
          ) : (
            logs.map((entry, index) => (
              <div key={`${index}-${entry.time}`} className={`log-row is-${entry.level}`}>
                <span className="log-time tabular-nums">{entry.time}</span>
                <span className="log-message">{entry.message}</span>
              </div>
            ))
          )}
        </div>
      )}
    </section>
  )
}
