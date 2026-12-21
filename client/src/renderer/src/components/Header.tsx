import type { ReactElement } from 'react'
import type { GameInfo, UpdateEvent } from '@shared/protocol'
import { BrandMark, SpinnerIcon } from './Icons'

interface HeaderProps {
  version: string | null
  games: readonly GameInfo[]
  selectedGame: GameInfo | null
  busy: boolean
  crashed: boolean
  update: UpdateEvent | null
  onSelectGame: (gameId: string) => void
  onCheckUpdate: () => void
}

export function Header({
  version,
  games,
  selectedGame,
  busy,
  crashed,
  update,
  onSelectGame,
  onCheckUpdate
}: HeaderProps): ReactElement {
  const showSelector = games.length > 1
  const canCheckUpdate = !busy && !crashed

  return (
    <header className="app-header">
      <div className="header-left">
        <div className="brand">
          <BrandMark />
          <span className="brand-name">绝区零电玩店</span>
        </div>

        {selectedGame && (
          <>
            <span className="header-divider" aria-hidden="true" />
            {showSelector ? (
              <div className="game-selector-group">
                <div className="segmented" role="tablist" aria-label="选择游戏">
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
            <span>检查更新中</span>
          </span>
        )}

        {update && update.state === 'latest' && (
          <button
            type="button"
            className="update-latest-btn"
            disabled={!canCheckUpdate}
            title="点击重新检查更新"
            onClick={onCheckUpdate}
          >
            已是最新
          </button>
        )}

        {update && update.state === 'available' && (
          <span className="update-status is-accent">有新版本</span>
        )}

        {update && update.state === 'downloading' && (
          <span className="update-status is-accent">下载中</span>
        )}

        {update && update.state === 'installing' && (
          <span className="update-status is-accent">准备安装</span>
        )}

        {update && update.state === 'failed' && (
          <span className="update-failed-group">
            <span className="update-failed-text" title={update.message || '检查更新失败'}>
              {update.message || '检查更新失败'}
            </span>
            <button
              type="button"
              className="update-retry-btn"
              disabled={!canCheckUpdate}
              onClick={onCheckUpdate}
            >
              重试
            </button>
          </span>
        )}
      </div>
    </header>
  )
}
