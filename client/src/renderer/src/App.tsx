import { useCallback, useEffect, useReducer, useState, type ReactElement } from 'react'
import type { RendererCommand } from '@shared/protocol'
import type { Language } from '@shared/strings'
import { strings } from './language'
import {
  appReducer,
  getSelectedGame,
  getSelectedRounds,
  initialAppState,
  isBusyState
} from './state/reducer'
import { Header } from './components/Header'
import { UpdateBanner } from './components/UpdateBanner'
import { MainCard } from './components/MainCard'
import { ReadinessPanel } from './components/ReadinessPanel'
import { LogDrawer } from './components/LogDrawer'
import { CrashView } from './components/CrashView'

export function App(): ReactElement {
  const [state, dispatch] = useReducer(appReducer, initialAppState)
  const [actionError, setActionError] = useState<string | null>(null)
  const [switchingTo, setSwitchingTo] = useState<Language | null>(null)

  useEffect(() => {
    const unsubscribe = window.arcade.onEvent((event) => {
      dispatch({ type: 'event', event })
    })

    void window.arcade.getSnapshot().then((snapshot) => {
      dispatch({ type: 'hydrate', snapshot })
    })

    return unsubscribe
  }, [])

  const sendCommand = useCallback((command: RendererCommand) => {
    setActionError(null)
    void window.arcade.send(command).catch((err: unknown) => {
      setActionError(err instanceof Error ? err.message : String(err))
    })
  }, [])

  const handleOpenLogDir = useCallback(() => {
    setActionError(null)
    void window.arcade.openLogDir().catch((err: unknown) => {
      setActionError(err instanceof Error ? err.message : String(err))
    })
  }, [])

  const handleRelaunch = useCallback(() => {
    void window.arcade.relaunch().catch((err: unknown) => {
      setActionError(err instanceof Error ? err.message : String(err))
    })
  }, [])

  const handleSetLanguage = useCallback((language: Language) => {
    setActionError(null)
    setSwitchingTo(language)
    void window.arcade.setLanguage(language).catch((err: unknown) => {
      setSwitchingTo(null)
      setActionError(err instanceof Error ? err.message : String(err))
    })
  }, [])

  const busy = isBusyState(state.run)
  const selectedGame = getSelectedGame(state)
  const selectedRounds = getSelectedRounds(state)
  const canOpenLogDir = Boolean(state.hello?.logDir)

  useEffect(() => {
    if (!busy || state.crashed) return
    const onKeyDown = (event: KeyboardEvent): void => {
      if (event.key === 'Escape') {
        event.preventDefault()
        sendCommand({ type: 'stop' })
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [busy, state.crashed, sendCommand])

  return (
    <div className="app-shell">
      <Header
        version={state.hello?.version ?? null}
        games={state.hello?.games ?? []}
        selectedGame={selectedGame}
        busy={busy}
        crashed={state.crashed !== null}
        update={state.update}
        onSelectGame={(gameId) => dispatch({ type: 'select_game', gameId })}
        onCheckUpdate={() => sendCommand({ type: 'check_update' })}
        switchingTo={switchingTo}
        onSetLanguage={handleSetLanguage}
      />

      {!state.crashed && (
        <UpdateBanner
          update={state.update}
          busy={busy}
          onInstallUpdate={() => sendCommand({ type: 'install_update' })}
        />
      )}

      {actionError && (
        <div className="action-error-bar" role="alert">
          <span>{actionError}</span>
          <button
            type="button"
            className="inline-link-btn"
            onClick={() => setActionError(null)}
          >
            {strings.close}
          </button>
        </div>
      )}

      <main className="app-main">
        {state.crashed ? (
          <CrashView
            crash={state.crashed}
            canOpenLogDir={canOpenLogDir}
            onOpenLogDir={handleOpenLogDir}
            onRelaunch={handleRelaunch}
          />
        ) : (
          <div className="workspace-grid">
            <MainCard
              game={selectedGame}
              checks={state.checks}
              run={state.run}
              progress={state.progress}
              rounds={selectedRounds}
              canOpenLogDir={canOpenLogDir}
              onStepRounds={(delta) => {
                if (selectedGame) {
                  dispatch({ type: 'step_rounds', gameId: selectedGame.id, delta })
                }
              }}
              onSetRounds={(rounds) => {
                if (selectedGame) {
                  dispatch({ type: 'set_rounds', gameId: selectedGame.id, rounds })
                }
              }}
              onStart={(rounds) => {
                if (selectedGame) {
                  sendCommand({ type: 'start', gameId: selectedGame.id, rounds })
                }
              }}
              onStop={() => sendCommand({ type: 'stop' })}
              onOpenLogDir={handleOpenLogDir}
            />

            <ReadinessPanel checks={state.checks} />
          </div>
        )}
      </main>

      {!state.crashed && (
        <LogDrawer
          logs={state.logs}
          canOpenLogDir={canOpenLogDir}
          onOpenLogDir={handleOpenLogDir}
        />
      )}
    </div>
  )
}
