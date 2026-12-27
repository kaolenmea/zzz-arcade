import {
  PROTOCOL_VERSION,
  type BackendEvent,
  type CheckItem,
  type GameInfo,
  type LogLevel,
  type OcrCheckState,
  type ReadyCheckState,
  type RendererCommand,
  type RunState,
  type UpdateState
} from './protocol'

const READY_STATES = new Set<ReadyCheckState>(['ok', 'fail'])
const OCR_STATES = new Set<OcrCheckState>(['ok', 'fail', 'loading'])
const RUN_STATES = new Set<RunState>(['idle', 'armed', 'running', 'done', 'stopped', 'error'])
const LOG_LEVELS = new Set<LogLevel>(['info', 'warn', 'error'])
const UPDATE_STATES = new Set<UpdateState>([
  'checking',
  'latest',
  'available',
  'downloading',
  'installing',
  'failed'
])

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function expectString(obj: Record<string, unknown>, field: string, context: string): string {
  const val = obj[field]
  if (typeof val !== 'string') {
    throw new Error(`Protocol error (${context}): field ${field} must be a string`)
  }
  return val
}

function expectNullableString(
  obj: Record<string, unknown>,
  field: string,
  context: string
): string | null {
  const val = obj[field]
  if (val !== null && typeof val !== 'string') {
    throw new Error(`Protocol error (${context}): field ${field} must be a string or null`)
  }
  return val
}

function expectInt(obj: Record<string, unknown>, field: string, context: string): number {
  const val = obj[field]
  if (typeof val !== 'number' || !Number.isInteger(val)) {
    throw new Error(`Protocol error (${context}): field ${field} must be an integer`)
  }
  return val
}

function expectBoolean(obj: Record<string, unknown>, field: string, context: string): boolean {
  const val = obj[field]
  if (typeof val !== 'boolean') {
    throw new Error(`Protocol error (${context}): field ${field} must be a boolean`)
  }
  return val
}

function parseGameInfo(raw: unknown, index: number): GameInfo {
  const ctx = `hello.games[${index}]`
  if (!isRecord(raw)) {
    throw new Error(`Protocol error (${ctx}): must be an object`)
  }
  const minRounds = expectInt(raw, 'minRounds', ctx)
  const maxRounds = expectInt(raw, 'maxRounds', ctx)
  const defaultRounds = expectInt(raw, 'defaultRounds', ctx)
  if (minRounds < 1 || maxRounds < minRounds || defaultRounds < minRounds || defaultRounds > maxRounds) {
    throw new Error(`Protocol error (${ctx}): invalid range of rounds`)
  }
  return {
    id: expectString(raw, 'id', ctx),
    name: expectString(raw, 'name', ctx),
    subtitle: expectString(raw, 'subtitle', ctx),
    description: expectString(raw, 'description', ctx),
    supportedPages: expectString(raw, 'supportedPages', ctx),
    defaultRounds,
    minRounds,
    maxRounds
  }
}

function parseCheckItem<S extends string>(
  raw: unknown,
  allowed: Set<S>,
  context: string
): CheckItem<S> {
  if (!isRecord(raw)) {
    throw new Error(`Protocol error (${context}): must be an object`)
  }
  const state = expectString(raw, 'state', context) as S
  if (!allowed.has(state)) {
    throw new Error(`Protocol error (${context}): invalid state ${state}`)
  }
  return {
    state,
    text: expectString(raw, 'text', context)
  }
}

export function parseBackendEvent(line: string): BackendEvent {
  let raw: unknown
  try {
    raw = JSON.parse(line)
  } catch (err) {
    throw new Error(`Protocol error: cannot parse JSON from the backend: ${err instanceof Error ? err.message : String(err)}`)
  }
  if (!isRecord(raw)) {
    throw new Error('Protocol error: backend events must be JSON objects')
  }
  const type = expectString(raw, 'type', 'event')

  switch (type) {
    case 'hello': {
      const protocol = expectInt(raw, 'protocol', 'hello')
      if (protocol !== PROTOCOL_VERSION) {
        throw new Error(`Incompatible protocol version: expected v${PROTOCOL_VERSION}, got v${protocol}`)
      }
      const gamesRaw = raw.games
      if (!Array.isArray(gamesRaw) || gamesRaw.length === 0) {
        throw new Error('Protocol error (hello): games must be a non-empty array')
      }
      return {
        type: 'hello',
        protocol,
        version: expectString(raw, 'version', 'hello'),
        logDir: expectString(raw, 'logDir', 'hello'),
        games: gamesRaw.map((g, i) => parseGameInfo(g, i))
      }
    }
    case 'checks':
      return {
        type: 'checks',
        admin: parseCheckItem(raw.admin, READY_STATES, 'checks.admin'),
        ocr: parseCheckItem(raw.ocr, OCR_STATES, 'checks.ocr'),
        window: parseCheckItem(raw.window, READY_STATES, 'checks.window')
      }
    case 'run': {
      const state = expectString(raw, 'state', 'run') as RunState
      if (!RUN_STATES.has(state)) {
        throw new Error(`Protocol error (run): invalid run state ${state}`)
      }
      return {
        type: 'run',
        state,
        gameId: expectNullableString(raw, 'gameId', 'run'),
        summary: expectString(raw, 'summary', 'run')
      }
    }
    case 'progress_reset':
      return { type: 'progress_reset' }
    case 'progress': {
      const done = expectInt(raw, 'done', 'progress')
      const total = expectInt(raw, 'total', 'progress')
      if (done < 0 || total < 1) {
        throw new Error(`Protocol error (progress): invalid progress (${done}/${total})`)
      }
      return {
        type: 'progress',
        label: expectString(raw, 'label', 'progress'),
        done,
        total
      }
    }
    case 'log': {
      const level = expectString(raw, 'level', 'log') as LogLevel
      if (!LOG_LEVELS.has(level)) {
        throw new Error(`Protocol error (log): invalid log level ${level}`)
      }
      return {
        type: 'log',
        time: expectString(raw, 'time', 'log'),
        level,
        message: expectString(raw, 'message', 'log')
      }
    }
    case 'update': {
      const state = expectString(raw, 'state', 'update') as UpdateState
      if (!UPDATE_STATES.has(state)) {
        throw new Error(`Protocol error (update): invalid update state ${state}`)
      }
      return {
        type: 'update',
        state,
        version: expectNullableString(raw, 'version', 'update'),
        canInstall: expectBoolean(raw, 'canInstall', 'update'),
        message: expectString(raw, 'message', 'update')
      }
    }
    default:
      throw new Error(`Protocol error: unknown event type ${type}`)
  }
}

export function validateClientCommand(
  input: unknown,
  games?: readonly GameInfo[]
): RendererCommand {
  if (!isRecord(input)) {
    throw new Error('Invalid command: must be an object')
  }
  const type = input.type
  if (typeof type !== 'string') {
    throw new Error('Invalid command: missing field type')
  }

  switch (type) {
    case 'start': {
      const gameId = input.gameId
      const rounds = input.rounds
      if (typeof gameId !== 'string' || gameId.length === 0) {
        throw new Error('Invalid command (start): gameId must be a non-empty string')
      }
      if (typeof rounds !== 'number' || !Number.isInteger(rounds)) {
        throw new Error('Invalid command (start): rounds must be an integer')
      }
      if (games) {
        const game = games.find((g) => g.id === gameId)
        if (!game) {
          throw new Error(`Invalid command (start): unknown game ${gameId}`)
        }
        if (rounds < game.minRounds || rounds > game.maxRounds) {
          throw new Error(
            `Invalid command (start): rounds=${rounds} is outside [${game.minRounds}, ${game.maxRounds}]`
          )
        }
      }
      return { type: 'start', gameId, rounds }
    }
    case 'stop':
      return { type: 'stop' }
    case 'check_update':
      return { type: 'check_update' }
    case 'install_update':
      return { type: 'install_update' }
    default:
      throw new Error(`Command not allowed: ${type}`)
  }
}
