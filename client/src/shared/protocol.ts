import type { Language } from './strings'

export const PROTOCOL_VERSION = 1
export const MAX_LOGS = 2000
export const MAX_STDERR_LINES = 200

export interface GameInfo {
  id: string
  name: string
  subtitle: string
  description: string
  supportedPages: string
  defaultRounds: number
  minRounds: number
  maxRounds: number
}

export interface HelloEvent {
  type: 'hello'
  protocol: number
  version: string
  logDir: string
  games: GameInfo[]
}

export type ReadyCheckState = 'ok' | 'fail'
export type OcrCheckState = 'ok' | 'fail' | 'loading'

export interface CheckItem<S extends string = ReadyCheckState> {
  state: S
  text: string
}

export interface ChecksEvent {
  type: 'checks'
  admin: CheckItem<ReadyCheckState>
  ocr: CheckItem<OcrCheckState>
  window: CheckItem<ReadyCheckState>
}

export type RunState = 'idle' | 'armed' | 'running' | 'done' | 'stopped' | 'error'

export interface RunEvent {
  type: 'run'
  state: RunState
  gameId: string | null
  summary: string
}

export interface ProgressResetEvent {
  type: 'progress_reset'
}

export interface ProgressEvent {
  type: 'progress'
  label: string
  done: number
  total: number
}

export type LogLevel = 'info' | 'warn' | 'error'

export interface LogEvent {
  type: 'log'
  time: string
  level: LogLevel
  message: string
}

export type UpdateState =
  | 'checking'
  | 'latest'
  | 'available'
  | 'downloading'
  | 'installing'
  | 'failed'

export interface UpdateEvent {
  type: 'update'
  state: UpdateState
  version: string | null
  canInstall: boolean
  message: string
}

export type BackendEvent =
  | HelloEvent
  | ChecksEvent
  | RunEvent
  | ProgressResetEvent
  | ProgressEvent
  | LogEvent
  | UpdateEvent

export interface ProgressItem {
  label: string
  done: number
  total: number
}

export interface BackendCrash {
  exitCode: number | null
  signal: string | null
  stderrTail: string[]
}

export interface BackendCrashedEvent {
  type: 'backend_crashed'
  crash: BackendCrash
}

export type StreamEvent = BackendEvent | BackendCrashedEvent

export interface BackendSnapshot {
  hello: HelloEvent | null
  checks: ChecksEvent | null
  run: RunEvent | null
  progress: ProgressItem[]
  update: UpdateEvent | null
  logs: LogEvent[]
  crashed: BackendCrash | null
}

export interface StartCommand {
  type: 'start'
  gameId: string
  rounds: number
}

export interface StopCommand {
  type: 'stop'
}

export interface CheckUpdateCommand {
  type: 'check_update'
}

export interface InstallUpdateCommand {
  type: 'install_update'
}

export interface ShutdownCommand {
  type: 'shutdown'
}

export type RendererCommand =
  | StartCommand
  | StopCommand
  | CheckUpdateCommand
  | InstallUpdateCommand

export type ClientCommand = RendererCommand | ShutdownCommand

export interface ArcadeBridge {
  getSnapshot: () => Promise<BackendSnapshot>
  onEvent: (listener: (event: StreamEvent) => void) => () => void
  send: (command: RendererCommand) => Promise<void>
  openLogDir: () => Promise<void>
  relaunch: () => Promise<void>
  setLanguage: (language: Language) => Promise<void>
}
