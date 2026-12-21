import type { ReactElement } from 'react'
import type { ChecksEvent, OcrCheckState, ReadyCheckState } from '@shared/protocol'
import { CheckCircleIcon, ErrorCircleIcon, SpinnerIcon } from './Icons'

interface ReadinessPanelProps {
  checks: ChecksEvent | null
}

function StatusIcon({ state }: { state: ReadyCheckState | OcrCheckState }): ReactElement {
  if (state === 'ok') return <CheckCircleIcon />
  if (state === 'loading') return <SpinnerIcon size={16} />
  return <ErrorCircleIcon />
}

export function ReadinessPanel({ checks }: ReadinessPanelProps): ReactElement {
  const rows: Array<{
    key: string
    label: string
    state: ReadyCheckState | OcrCheckState
    text: string
  }> = checks
    ? [
        { key: 'admin', label: '管理员权限', state: checks.admin.state, text: checks.admin.text },
        { key: 'ocr', label: 'OCR 模型', state: checks.ocr.state, text: checks.ocr.text },
        { key: 'window', label: '游戏窗口', state: checks.window.state, text: checks.window.text }
      ]
    : [
        { key: 'admin', label: '管理员权限', state: 'loading', text: '检查中…' },
        { key: 'ocr', label: 'OCR 模型', state: 'loading', text: '检查中…' },
        { key: 'window', label: '游戏窗口', state: 'loading', text: '检查中…' }
      ]

  return (
    <aside className="card readiness-card" aria-label="准备情况" data-testid="readiness-panel">
      <h2 className="readiness-title">准备情况</h2>
      <ul className="readiness-list">
        {rows.map((row) => (
          <li key={row.key} className={`readiness-row is-${row.state}`} data-testid={`check-${row.key}`}>
            <span className="readiness-icon">
              <StatusIcon state={row.state} />
            </span>
            <div className="readiness-content">
              <span className="readiness-label">{row.label}</span>
              <span className="readiness-text">{row.text}</span>
            </div>
          </li>
        ))}
      </ul>
    </aside>
  )
}
