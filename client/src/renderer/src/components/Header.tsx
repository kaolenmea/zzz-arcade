import type { ReactElement } from 'react'
import type { GameInfo, UpdateEvent } from '@shared/protocol'
import { LANGUAGES, LANGUAGE_NAMES, type Language } from '@shared/strings'
import { language, strings } from '@renderer/language'
import { BrandMark, SpinnerIcon } from './Icons'

interface HeaderProps {
  version: string | null
  games: readonly GameInfo[]
  selectedGame: GameInfo | null
  busy: boolean
  crashed: boolean
  update: UpdateEvent | null
  switchingTo: Language | null
  onSelectGame: (gameId: string) => void
  onCheckUpdate: () => void
  onSetLanguage: (language: Language) => void
}

export function Header({
  version,
  games,
  selectedGame,
  busy,
  crashed,
  update,
  switchingTo,
  onSelectGame,
  onCheckUpdate,
  onSetLanguage
}: HeaderProps): ReactElement {
  const showSelector = games.length > 1
  const canCheckUpdate = !busy && !crashed
  // Changing the language restarts the backend, so it must not interrupt a game or update
  const canSetLanguage =
    !busy && !switchingTo && update?.state !== 'downloading' && update?.state !== 'installing'

  return (
    <header className="app-header">
      <div className="header-left">
        <div className="brand">
          <BrandMark />
          <span className="brand-name">{strings.appName}</span>
        </div>

        {selectedGame && (
          <>
            <span className="header-divider" aria-hidden="true" />
            {showSelector ? (
              <div className="game-selector-group">
                <div className="segmented" role="tablist" aria-label={strings.selectGame}>
                  {games.map((game) => {
                    const active = game.id === selectedGame.id
                    return (
                      <button
                        key={game.id}
                        type="button"
                        role="tab"
                        aria-selected={active}
                        className={`segmented-item${active ? ' is-active' : ''}`}
                        disabled={busy || crashed}
                        onClick={() => onSelectGame(game.id)}
                      >
                        {game.name}
                      </button>
                    )
                  })}
                </div>
                <span className="game-subtitle">{selectedGame.subtitle}</span>
              </div>
            ) : (
              <div className="game-heading">
                <span className="game-name">{selectedGame.name}</span>
                <span className="game-subtitle">{selectedGame.subtitle}</span>
              </div>
            )}
          </>
        )}
      </div>

      <div className="header-right">
        {version && <span className="version-tag tabular-nums">v{version}</span>}

        {update && update.state === 'checking' && (
          <span className="update-status is-checking">
            <SpinnerIcon size={14} />
            <span>{strings.checkingUpdate}</span>
          </span>
        )}

        {update && update.state === 'latest' && (
          <button
            type="button"
            className="update-latest-btn"
            disabled={!canCheckUpdate}
            title={strings.recheckUpdate}
            onClick={onCheckUpdate}
          >
            {strings.upToDate}
          </button>
        )}

        {update && update.state === 'available' && (
          <span className="update-status is-accent">{strings.hasUpdate}</span>
        )}

        {update && update.state === 'downloading' && (
          <span className="update-status is-accent">{strings.downloading}</span>
        )}

        {update && update.state === 'installing' && (
          <span className="update-status is-accent">{strings.preparingInstall}</span>
        )}

        {update && update.state === 'failed' && (
          <span className="update-failed-group">
            <span className="update-failed-text" title={update.message}>
              {update.message}
            </span>
            <button
              type="button"
              className="update-retry-btn"
              disabled={!canCheckUpdate}
              onClick={onCheckUpdate}
            >
              {strings.retry}
            </button>
          </span>
        )}

        <select
          className="language-select"
          aria-label={strings.language}
          title={strings.language}
          data-testid="language-select"
          value={switchingTo ?? language}
          disabled={!canSetLanguage}
          onChange={(event) => onSetLanguage(event.target.value as Language)}
        >
          {LANGUAGES.map((item) => (
            <option key={item} value={item}>
              {LANGUAGE_NAMES[item]}
            </option>
          ))}
        </select>
      </div>
    </header>
  )
}
