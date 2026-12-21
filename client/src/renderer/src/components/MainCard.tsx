import { useEffect, useState, type KeyboardEvent, type ReactElement } from 'react'
import type { ChecksEvent, GameInfo, ProgressItem, RunEvent } from '@shared/protocol'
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
    run.state === 'done' ? '已完成' : run.state === 'error' ? '运行出错' : '已停止'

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
          <span>打开日志目录</span>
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
  const reasonNames = missing.map((item) => item.label).join('、')

  return (
    <div className="not-ready-section" data-testid="not-ready-view">
      <h1 className="card-heading tabular-nums">还差 {missing.length} 项准备</h1>

      <ul className="missing-list">
        {missing.map((item) => (
          <li key={item.key} className="missing-item">
            <span className="missing-icon">
              <ErrorCircleIcon />
            </span>
            <div className="missing-copy">
              <div className="missing-title-row">
                <span className="missing-label">{item.label}</span>
                {item.key === 'ocr' && (
                  <button
                    type="button"
                    className="inline-link-btn"
                    disabled={!canOpenLogDir}
                    onClick={onOpenLogDir}
                  >
                    打开日志目录
                  </button>
                )}
              </div>
              <p className="missing-solution">{item.solution}</p>
              {item.detail && !item.detail.includes(item.solution) && (
                <p className="missing-detail">{item.detail}</p>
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
          <span>开始</span>
        </button>
        <p className="disabled-reason" data-testid="start-disabled-reason">
          请先完成以上准备（{reasonNames}）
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
          <span>正在连接后台…</span>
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
            <span>已待命</span>
          </div>
          <h1 className="armed-heading">切到游戏，按 F9 开始</h1>
          <p className="armed-subtitle">F10 或切走游戏窗口会立即停止</p>
          {checks.ocr.state === 'loading' && (
            <p className="armed-note">OCR 模型正在加载，就绪后即可响应 F9</p>
          )}
          <div className="armed-actions">
            <button
              type="button"
              className="btn btn-secondary-md"
              data-testid="cancel-btn"
              onClick={onStop}
            >
              取消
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
            <span>运行中</span>
          </div>
          <p className="running-summary tabular-nums" data-testid="run-summary">
            {run.summary}
          </p>
        </div>

        <div className="running-progress">
          {progress.length > 0 ? (
            <ProgressBars items={progress} />
          ) : (
            <p className="progress-placeholder">正在初始化进度…</p>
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
            <span>停止（F10）</span>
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

  const roundsDescription =
    game.id === 'mach25'
      ? `最多 ${rounds} 局，30 项成就全部完成会提前结束`
      : `最多 ${rounds} 局，全部成就完成会提前结束`

  return (
    <section className="card main-card" data-testid="main-card">
      {terminal && (
        <ResultBanner run={run} canOpenLogDir={canOpenLogDir} onOpenLogDir={onOpenLogDir} />
      )}

      {terminal && progress.length > 0 && (
        <div className="last-progress-block">
          <span className="section-caption">上次进度</span>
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
          {!terminal && <h1 className="card-heading">准备就绪</h1>}

          <div className="rounds-panel">
            <div className="rounds-row">
              <label className="rounds-label" htmlFor="rounds-input">
                局数上限
              </label>

              <div className="stepper">
                <button
                  type="button"
                  className="stepper-btn"
                  aria-label="减少局数"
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
                  aria-label="局数上限"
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
                  aria-label="增加局数"
                  data-testid="rounds-inc"
                  disabled={rounds >= game.maxRounds}
                  onClick={() => onStepRounds(ROUNDS_STEP)}
                >
                  +
                </button>
              </div>

              <span className="rounds-range tabular-nums">
                范围 {game.minRounds}–{game.maxRounds}
              </span>
            </div>

            <p className="rounds-desc tabular-nums" data-testid="rounds-desc">
              {roundsDescription}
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
              <span>开始</span>
            </button>
            <p className="start-hint">点开始后切到游戏按 F9</p>
          </div>

          <div className="ready-meta">
            <p className="supported-pages">
              <span className="supported-pages-label">支持起始页面：</span>
              <span>{game.supportedPages}</span>
            </p>
            {checks.ocr.state === 'loading' && (
              <p className="ocr-loading-note">OCR 模型正在后台加载，开始后会自动等待加载完成</p>
            )}
          </div>
        </div>
      )}
    </section>
  )
}
