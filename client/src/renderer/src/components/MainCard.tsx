import { useEffect, useState, type KeyboardEvent, type ReactElement } from 'react'
import type { ChecksEvent, GameInfo, ProgressItem, RunEvent } from '@shared/protocol'
import { strings } from '@renderer/language'
import {
  clampRounds,
  getMissingChecks,
  isTerminalRunState,
  type MissingCheckItem
} from '@renderer/state/reducer'
import {
  CheckCircleIcon,
  ErrorCircleIcon,
  FolderIcon,
  InfoCircleIcon,
  PlayIcon,
  SpinnerIcon,
  StopIcon
} from './Icons'

const ROUNDS_STEP = 5

interface MainCardProps {
  game: GameInfo | null
  checks: ChecksEvent | null
  run: RunEvent | null
  progress: readonly ProgressItem[]
  rounds: number
  canOpenLogDir: boolean
  onStepRounds: (delta: number) => void
  onSetRounds: (rounds: number) => void
  onStart: (rounds: number) => void
  onStop: () => void
  onOpenLogDir: () => void
}

function ProgressBars({
  items,
  muted = false
}: {
  items: readonly ProgressItem[]
  muted?: boolean
}): ReactElement {
  return (
    <div className={`progress-list${muted ? ' is-muted' : ''}`} data-testid="progress-list">
      {items.map((item) => {
        const completed = item.done >= item.total
        return (
          <div key={item.label} className="progress-item" data-testid={`progress-${item.label}`}>
            <div className="progress-meta">
              <span className="progress-label">{item.label}</span>
              <span className="progress-value tabular-nums">
                {item.done}/{item.total}
              </span>
            </div>
            <progress
              className={`progress-bar${completed ? ' is-complete' : ''}`}
              value={Math.min(item.done, item.total)}
              max={item.total}
              aria-label={`${item.label} ${item.done}/${item.total}`}
            />
          </div>
        )
      })}
    </div>
  )
}

function ResultBanner({
  run,
  canOpenLogDir,
  onOpenLogDir
}: {
  run: RunEvent
  canOpenLogDir: boolean
  onOpenLogDir: () => void
}): ReactElement {
  const variant =
    run.state === 'done' ? 'is-done' : run.state === 'error' ? 'is-error' : 'is-stopped'
  const title =
    run.state === 'done' ? strings.done : run.state === 'error' ? strings.failed : strings.stopped

  return (
    <div className={`result-banner ${variant}`} role="status" data-testid="result-banner">
      <div className="result-banner-main">
        <span className="result-banner-icon">
          {run.state === 'done' && <CheckCircleIcon />}
          {run.state === 'stopped' && <InfoCircleIcon />}
          {run.state === 'error' && <ErrorCircleIcon />}
        </span>
        <div className="result-banner-copy">
          <span className="result-banner-title">{title}</span>
          <span className="result-banner-summary">{run.summary}</span>
        </div>
      </div>

      {run.state === 'error' && (
        <button
          type="button"
          className="btn btn-secondary-sm"
          disabled={!canOpenLogDir}
          onClick={onOpenLogDir}
        >
          <FolderIcon />
          <span>{strings.openLogDir}</span>
        </button>
      )}
    </div>
  )
}

function NotReadySection({
  missing,
  canOpenLogDir,
  onOpenLogDir
}: {
  missing: readonly MissingCheckItem[]
  canOpenLogDir: boolean
  onOpenLogDir: () => void
}): ReactElement {
  return (
    <div className="not-ready-section" data-testid="not-ready-view">
      <h1 className="card-heading tabular-nums">{strings.missingCount(missing.length)}</h1>

      <ul className="missing-list">
        {missing.map(({ key, detail }) => (
          <li key={key} className="missing-item">
            <span className="missing-icon">
              <ErrorCircleIcon />
            </span>
            <div className="missing-copy">
              <div className="missing-title-row">
                <span className="missing-label">{strings.checks[key].label}</span>
                {key === 'ocr' && (
                  <button
                    type="button"
                    className="inline-link-btn"
                    disabled={!canOpenLogDir}
                    onClick={onOpenLogDir}
                  >
                    {strings.openLogDir}
                  </button>
                )}
              </div>
              <p className="missing-solution">{strings.checks[key].solution}</p>
              {!detail.includes(strings.checks[key].solution) && (
                <p className="missing-detail">{detail}</p>
              )}
            </div>
          </li>
        ))}
      </ul>

      <div className="cta-block">
        <button
          type="button"
          className="btn btn-primary-lg"
          disabled
          data-testid="start-btn"
        >
          <PlayIcon />
          <span>{strings.start}</span>
        </button>
        <p className="disabled-reason" data-testid="start-disabled-reason">
          {strings.finishFirst(missing.map(({ key }) => strings.checks[key].label))}
        </p>
      </div>
    </div>
  )
}

export function MainCard({
  game,
  checks,
  run,
  progress,
  rounds,
  canOpenLogDir,
  onStepRounds,
  onSetRounds,
  onStart,
  onStop,
  onOpenLogDir
}: MainCardProps): ReactElement {
  const [draft, setDraft] = useState(String(rounds))
  const [editing, setEditing] = useState(false)

  useEffect(() => {
    if (!editing) {
      setDraft(String(rounds))
    }
  }, [rounds, editing])

  if (!game || !checks || !run) {
    return (
      <section className="card main-card is-loading" aria-busy="true">
        <div className="loading-state">
          <SpinnerIcon size={20} />
          <span>{strings.connecting}</span>
        </div>
      </section>
    )
  }

  if (run.state === 'armed') {
    return (
      <section className="card main-card is-armed" data-testid="armed-view">
        <div className="armed-body">
          <div className="status-pill is-armed">
            <span className="armed-dot" aria-hidden="true" />
            <span>{strings.armed}</span>
          </div>
          <h1 className="armed-heading">{strings.armedHeading}</h1>
          <p className="armed-subtitle">{strings.armedHint}</p>
          {checks.ocr.state === 'loading' && (
            <p className="armed-note">{strings.armedOcrLoading}</p>
          )}
          <div className="armed-actions">
            <button
              type="button"
              className="btn btn-secondary-md"
              data-testid="cancel-btn"
              onClick={onStop}
            >
              {strings.cancel}
            </button>
          </div>
        </div>
      </section>
    )
  }

  if (run.state === 'running') {
    return (
      <section className="card main-card is-running" data-testid="running-view">
        <div className="running-header">
          <div className="status-pill is-running">
            <span className="running-dot" aria-hidden="true" />
            <span>{strings.running}</span>
          </div>
          <p className="running-summary tabular-nums" data-testid="run-summary">
            {run.summary}
          </p>
        </div>

        <div className="running-progress">
          {progress.length > 0 ? (
            <ProgressBars items={progress} />
          ) : (
            <p className="progress-placeholder">{strings.initializingProgress}</p>
          )}
        </div>

        <div className="running-actions">
          <button
            type="button"
            className="btn btn-danger-outline"
            data-testid="stop-btn"
            onClick={onStop}
          >
            <StopIcon />
            <span>{strings.stop}</span>
          </button>
        </div>
      </section>
    )
  }

  const missing = getMissingChecks(checks)
  const terminal = isTerminalRunState(run)

  const commitDraft = (): number => {
    const parsed = Number.parseInt(draft.trim(), 10)
    const next = Number.isNaN(parsed)
      ? rounds
      : clampRounds(parsed, game.minRounds, game.maxRounds)
    setEditing(false)
    setDraft(String(next))
    onSetRounds(next)
    return next
  }

  const handleInputKeyDown = (event: KeyboardEvent<HTMLInputElement>): void => {
    if (event.key === 'Enter') {
      event.currentTarget.blur()
    }
  }

  const handleStartClick = (): void => {
    const effective = editing ? commitDraft() : rounds
    onStart(effective)
  }

  return (
    <section className="card main-card" data-testid="main-card">
      {terminal && (
        <ResultBanner run={run} canOpenLogDir={canOpenLogDir} onOpenLogDir={onOpenLogDir} />
      )}

      {terminal && progress.length > 0 && (
        <div className="last-progress-block">
          <span className="section-caption">{strings.lastProgress}</span>
          <ProgressBars items={progress} muted />
        </div>
      )}

      {missing.length > 0 ? (
        <NotReadySection
          missing={missing}
          canOpenLogDir={canOpenLogDir}
          onOpenLogDir={onOpenLogDir}
        />
      ) : (
        <div className="ready-section" data-testid="ready-view">
          {!terminal && <h1 className="card-heading">{strings.ready}</h1>}

          <div className="rounds-panel">
            <div className="rounds-row">
              <label className="rounds-label" htmlFor="rounds-input">
                {strings.roundLimit}
              </label>

              <div className="stepper">
                <button
                  type="button"
                  className="stepper-btn"
                  aria-label={strings.fewerRounds}
                  data-testid="rounds-dec"
                  disabled={rounds <= game.minRounds}
                  onClick={() => onStepRounds(-ROUNDS_STEP)}
                >
                  −
                </button>
                <input
                  id="rounds-input"
                  type="text"
                  inputMode="numeric"
                  className="stepper-input tabular-nums"
                  aria-label={strings.roundLimit}
                  data-testid="rounds-input"
                  value={draft}
                  onFocus={() => setEditing(true)}
                  onChange={(e) => setDraft(e.target.value)}
                  onBlur={commitDraft}
                  onKeyDown={handleInputKeyDown}
                />
                <button
                  type="button"
                  className="stepper-btn"
                  aria-label={strings.moreRounds}
                  data-testid="rounds-inc"
                  disabled={rounds >= game.maxRounds}
                  onClick={() => onStepRounds(ROUNDS_STEP)}
                >
                  +
                </button>
              </div>

              <span className="rounds-range tabular-nums">
                {strings.roundRange(game.minRounds, game.maxRounds)}
              </span>
            </div>

            <p className="rounds-desc tabular-nums" data-testid="rounds-desc">
              {strings.roundsDescription(rounds)}
            </p>
          </div>

          <div className="cta-block">
            <button
              type="button"
              className="btn btn-primary-lg"
              data-testid="start-btn"
              onClick={handleStartClick}
            >
              <PlayIcon />
              <span>{strings.start}</span>
            </button>
            <p className="start-hint">{strings.startHint}</p>
          </div>

          <div className="ready-meta">
            <p className="supported-pages">
              <span className="supported-pages-label">{strings.supportedPages}</span>
              <span>{game.supportedPages}</span>
            </p>
            {checks.ocr.state === 'loading' && (
              <p className="ocr-loading-note">{strings.readyOcrLoading}</p>
            )}
          </div>
        </div>
      )}
    </section>
  )
}
