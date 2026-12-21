import {
  MAX_LOGS,
  type BackendCrash,
  type BackendSnapshot,
  type ChecksEvent,
  type GameInfo,
  type HelloEvent,
  type LogEvent,
  type ProgressItem,
  type RunEvent,
  type StreamEvent,
  type UpdateEvent
} from '@shared/protocol'

export interface AppState {
  hydrated: boolean
  hello: HelloEvent | null
  checks: ChecksEvent | null
  run: RunEvent | null
  progress: ProgressItem[]
  update: UpdateEvent | null
  logs: LogEvent[]
  crashed: BackendCrash | null
  selectedGameId: string | null
  roundsByGame: Record<string, number>
}

export type AppAction =
  | { type: 'hydrate'; snapshot: BackendSnapshot }
  | { type: 'event'; event: StreamEvent }
  | { type: 'select_game'; gameId: string }
  | { type: 'set_rounds'; gameId: string; rounds: number }
  | { type: 'step_rounds'; gameId: string; delta: number }

export interface MissingCheckItem {
  key: 'admin' | 'window' | 'ocr'
  label: string
  detail: string
  solution: string
}

export const initialAppState: AppState = {
  hydrated: false,
  hello: null,
  checks: null,
  run: null,
  progress: [],
  update: null,
  logs: [],
  crashed: null,
  selectedGameId: null,
  roundsByGame: {}
}

export function clampRounds(value: number, min: number, max: number): number {
  const rounded = Math.round(value)
  if (rounded < min) return min
  if (rounded > max) return max
  return rounded
}

export function isBusyState(run: RunEvent | null): boolean {
  return run?.state === 'armed' || run?.state === 'running'
}

export function isTerminalRunState(run: RunEvent | null): boolean {
  return run?.state === 'done' || run?.state === 'stopped' || run?.state === 'error'
}

export function getMissingChecks(checks: ChecksEvent | null): MissingCheckItem[] {
  if (!checks) return []
  const missing: MissingCheckItem[] = []
  if (checks.admin.state === 'fail') {
    missing.push({
      key: 'admin',
      label: '管理员权限',
      detail: checks.admin.text,
      solution: '右键以管理员身份运行'
    })
  }
  if (checks.window.state === 'fail') {
    missing.push({
      key: 'window',
      label: '游戏窗口',
      detail: checks.window.text,
      solution: '打开《绝区零》放到主屏，16:9 且 ≥1280×720'
    })
  }
  if (checks.ocr.state === 'fail') {
    missing.push({
      key: 'ocr',
      label: 'OCR 模型',
      detail: checks.ocr.text,
      solution: '请打开日志目录查看失败原因'
    })
  }
  return missing
}

export function isReadyToStart(state: AppState): boolean {
  if (!state.hello || !state.checks || !state.run || state.crashed) {
    return false
  }
  return getMissingChecks(state.checks).length === 0
}

export function canStartRun(state: AppState): boolean {
  return isReadyToStart(state) && !isBusyState(state.run)
}

export function getSelectedGame(state: AppState): GameInfo | null {
  const games = state.hello?.games
  if (!games || games.length === 0) return null
  if (state.selectedGameId) {
    const found = games.find((g) => g.id === state.selectedGameId)
    if (found) return found
  }
  return games[0]
}

export function getSelectedRounds(state: AppState): number {
  const game = getSelectedGame(state)
  if (!game) return 0
  return state.roundsByGame[game.id] ?? game.defaultRounds
}

function initGameSelection(
  games: readonly GameInfo[],
  preferredId: string | null,
  existingRounds: Record<string, number>
): { selectedGameId: string; roundsByGame: Record<string, number> } {
  const selectedGameId =
    preferredId && games.some((g) => g.id === preferredId) ? preferredId : games[0].id

  const roundsByGame: Record<string, number> = {}
  for (const game of games) {
    const prev = existingRounds[game.id]
    roundsByGame[game.id] =
      typeof prev === 'number' && Number.isFinite(prev)
        ? clampRounds(prev, game.minRounds, game.maxRounds)
        : game.defaultRounds
  }

  return { selectedGameId, roundsByGame }
}

function upsertProgress(
  list: readonly ProgressItem[],
  label: string,
  done: number,
  total: number
): ProgressItem[] {
  const index = list.findIndex((item) => item.label === label)
  if (index === -1) {
    return [...list, { label, done, total }]
  }
  const next = [...list]
  next[index] = { label, done, total }
  return next
}

function appendLog(logs: readonly LogEvent[], entry: LogEvent): LogEvent[] {
  if (logs.length >= MAX_LOGS) {
    return [...logs.slice(-(MAX_LOGS - 1)), entry]
  }
  return [...logs, entry]
}

export function appReducer(state: AppState, action: AppAction): AppState {
  switch (action.type) {
    case 'hydrate': {
      const { snapshot } = action
      const games = snapshot.hello?.games
      const preferred = snapshot.run?.gameId ?? state.selectedGameId
      const selection =
        games && games.length > 0
          ? initGameSelection(games, preferred, state.roundsByGame)
          : { selectedGameId: state.selectedGameId, roundsByGame: state.roundsByGame }

      return {
        hydrated: true,
        hello: snapshot.hello,
        checks: snapshot.checks,
        run: snapshot.run,
        progress: snapshot.progress.map((item) => ({ ...item })),
        update: snapshot.update,
        logs: snapshot.logs.slice(-MAX_LOGS),
        crashed: snapshot.crashed,
        selectedGameId: selection.selectedGameId,
        roundsByGame: selection.roundsByGame
      }
    }

    case 'event': {
      const { event } = action
      switch (event.type) {
        case 'hello': {
          const selection = initGameSelection(
            event.games,
            state.run?.gameId ?? state.selectedGameId,
            state.roundsByGame
          )
          return {
            ...state,
            hello: event,
            selectedGameId: selection.selectedGameId,
            roundsByGame: selection.roundsByGame
          }
        }

        case 'checks':
          return { ...state, checks: event }

        case 'run': {
          const games = state.hello?.games
          const nextSelected =
            event.gameId && games?.some((g) => g.id === event.gameId)
              ? event.gameId
              : state.selectedGameId
          return {
            ...state,
            run: event,
            selectedGameId: nextSelected
          }
        }

        case 'progress_reset':
          return { ...state, progress: [] }

        case 'progress':
          return {
            ...state,
            progress: upsertProgress(state.progress, event.label, event.done, event.total)
          }

        case 'log':
          return {
            ...state,
            logs: appendLog(state.logs, event)
          }

        case 'update':
          return { ...state, update: event }

        case 'backend_crashed':
          return { ...state, crashed: event.crash }
      }
    }

    case 'select_game': {
      if (isBusyState(state.run)) return state
      const games = state.hello?.games
      if (!games || !games.some((g) => g.id === action.gameId)) return state
      return { ...state, selectedGameId: action.gameId }
    }

    case 'set_rounds': {
      if (isBusyState(state.run)) return state
      const game = state.hello?.games.find((g) => g.id === action.gameId)
      if (!game || !Number.isFinite(action.rounds)) return state
      return {
        ...state,
        roundsByGame: {
          ...state.roundsByGame,
          [game.id]: clampRounds(action.rounds, game.minRounds, game.maxRounds)
        }
      }
    }

    case 'step_rounds': {
      if (isBusyState(state.run)) return state
      const game = state.hello?.games.find((g) => g.id === action.gameId)
      if (!game) return state
      const current = state.roundsByGame[game.id] ?? game.defaultRounds
      return {
        ...state,
        roundsByGame: {
          ...state.roundsByGame,
          [game.id]: clampRounds(current + action.delta, game.minRounds, game.maxRounds)
        }
      }
    }
  }
}
