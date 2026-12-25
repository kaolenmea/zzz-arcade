import type { ReactElement } from 'react'
import type { CheckItem, ChecksEvent, OcrCheckState } from '@shared/protocol'
import { strings } from '@renderer/language'
import { CheckCircleIcon, ErrorCircleIcon, SpinnerIcon } from './Icons'

const CHECK_KEYS = ['admin', 'ocr', 'window'] as const

interface ReadinessPanelProps {
  checks: ChecksEvent | null
}

function StatusIcon({ state }: { state: OcrCheckState }): ReactElement {
  if (state === 'ok') return <CheckCircleIcon />
  if (state === 'loading') return <SpinnerIcon size={16} />
  return <ErrorCircleIcon />
}

export function ReadinessPanel({ checks }: ReadinessPanelProps): ReactElement {
  const rows = CHECK_KEYS.map((key) => {
    const item: CheckItem<OcrCheckState> = checks?.[key] ?? { state: 'loading', text: strings.checking }
    return { key, label: strings.checks[key].label, state: item.state, text: item.text }
  })

  return (
    <aside className="card readiness-card" aria-label={strings.readiness} data-testid="readiness-panel">
      <h2 className="readiness-title">{strings.readiness}</h2>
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
