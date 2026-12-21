import { describe, expect, it } from 'vitest'
import {
  MAX_LOGS,
  type BackendSnapshot,
  type ChecksEvent,
  type GameInfo,
  type HelloEvent,
  type LogEvent
} from '@shared/protocol'
import {
  appReducer,
  canStartRun,
  clampRounds,
  getMissingChecks,
  getSelectedGame,
  getSelectedRounds,
  initialAppState,
  isBusyState,
  isReadyToStart,
  isTerminalRunState,
  type AppState
} from '@renderer/state/reducer'

const MACH25: GameInfo = {
  id: 'mach25',
  name: '25 马赫',
  subtitle: '全成就自动游玩 · 5 车 30 项成就',
  description: '自动刷成就',
  supportedPages: '电玩店卡带 / 开始游戏 / 选车 / 成就 / 结算页',
  defaultRounds: 80,
  minRounds: 1,
  maxRounds: 200
}

const SNAKE: GameInfo = {
  id: 'snake',
  name: '噬魂犬',
  subtitle: '无尽模式测试项目',
  description: '测试多游戏切换',
  supportedPages: '开始页',
  defaultRounds: 10,
  minRounds: 1,
  maxRounds: 50
}

const HELLO_SINGLE: HelloEvent = {
  type: 'hello',
  protocol: 1,
  version: '0.2.0',
  logDir: '/tmp/zzz-arcade-logs',
  games: [MACH25]
}

const HELLO_MULTI: HelloEvent = {
  ...HELLO_SINGLE,
  games: [MACH25, SNAKE]
}

const CHECKS_OK: ChecksEvent = {
  type: 'checks',
  admin: { state: 'ok', text: '已获取' },
  ocr: { state: 'ok', text: 'PP-OCRv6 已加载' },
  window: { state: 'ok', text: '已检测到《绝区零》 1920×1080 · 主屏 16:9' }
}

function readyState(hello: HelloEvent = HELLO_SINGLE, checks: ChecksEvent = CHECKS_OK): AppState {
  let state = appReducer(initialAppState, { type: 'event', event: hello })
  state = appReducer(state, { type: 'event', event: checks })
  state = appReducer(state, {
    type: 'event',
    event: { type: 'run', state: 'idle', gameId: null, summary: '等待启动' }
  })
  return state
}

describe('appReducer & selectors', () => {
  it('initializes game selection and default rounds on hello', () => {
    const state = appReducer(initialAppState, { type: 'event', event: HELLO_MULTI })
    expect(state.selectedGameId).toBe('mach25')
    expect(getSelectedGame(state)?.id).toBe('mach25')
    expect(getSelectedRounds(state)).toBe(80)
    expect(state.roundsByGame).toEqual({ mach25: 80, snake: 10 })
  })

  it('determines readiness correctly including ocr loading as ready', () => {
    const loadingOcr = readyState(HELLO_SINGLE, {
      type: 'checks',
      admin: { state: 'ok', text: '已获取' },
      ocr: { state: 'loading', text: '加载中' },
      window: { state: 'ok', text: '已检测到《绝区零》 1920×1080 · 主屏 16:9' }
    })
    expect(getMissingChecks(loadingOcr.checks)).toEqual([])
    expect(isReadyToStart(loadingOcr)).toBe(true)
    expect(canStartRun(loadingOcr)).toBe(true)

    const allFail = readyState(HELLO_SINGLE, {
      type: 'checks',
      admin: { state: 'fail', text: '未获取' },
      ocr: { state: 'fail', text: '模型文件缺失' },
      window: { state: 'fail', text: '未检测到国服《绝区零》窗口' }
    })
    const missing = getMissingChecks(allFail.checks)
    expect(missing.map((m) => m.key)).toEqual(['admin', 'window', 'ocr'])
    expect(missing[0].solution).toContain('管理员')
    expect(missing[1].solution).toContain('16:9')
    expect(missing[2].detail).toBe('模型文件缺失')
    expect(isReadyToStart(allFail)).toBe(false)
    expect(canStartRun(allFail)).toBe(false)
  })

  it('handles run lifecycle and allows restarting right after terminal states', () => {
    let state = readyState()
    expect(canStartRun(state)).toBe(true)
    expect(isBusyState(state.run)).toBe(false)

    state = appReducer(state, {
      type: 'event',
      event: { type: 'run', state: 'armed', gameId: 'mach25', summary: '等待按 F9' }
    })
    expect(isBusyState(state.run)).toBe(true)
    expect(canStartRun(state)).toBe(false)

    state = appReducer(state, {
      type: 'event',
      event: { type: 'run', state: 'running', gameId: 'mach25', summary: '第 1 局 · 车 · 模式' }
    })
    expect(isBusyState(state.run)).toBe(true)
    expect(canStartRun(state)).toBe(false)

    for (const terminal of ['done', 'stopped', 'error'] as const) {
      const next = appReducer(state, {
        type: 'event',
        event: { type: 'run', state: terminal, gameId: 'mach25', summary: `结果-${terminal}` }
      })
      expect(isBusyState(next.run)).toBe(false)
      expect(isTerminalRunState(next.run)).toBe(true)
      expect(canStartRun(next)).toBe(true)
    }
  })

  it('merges progress in first-appearance order, keeps after terminal state, and clears on progress_reset', () => {
    let state = readyState()
    state = appReducer(state, {
      type: 'event',
      event: { type: 'progress', label: '成就', done: 10, total: 30 }
    })
    state = appReducer(state, {
      type: 'event',
      event: { type: 'progress', label: '局数', done: 1, total: 80 }
    })
    state = appReducer(state, {
      type: 'event',
      event: { type: 'progress', label: '成就', done: 14, total: 30 }
    })
    expect(state.progress).toEqual([
      { label: '成就', done: 14, total: 30 },
      { label: '局数', done: 1, total: 80 }
    ])

    // Terminal state preserves last progress bars
    state = appReducer(state, {
      type: 'event',
      event: { type: 'run', state: 'done', gameId: 'mach25', summary: '全部完成' }
    })
    expect(state.progress).toHaveLength(2)

    // Next run clears progress via progress_reset
    state = appReducer(state, { type: 'event', event: { type: 'progress_reset' } })
    expect(state.progress).toEqual([])
  })

  it('caps logs at MAX_LOGS (2000) retaining the most recent entries', () => {
    let state = readyState()
    const total = MAX_LOGS + 35
    for (let i = 0; i < total; i++) {
      const entry: LogEvent = {
        type: 'log',
        time: '12:00:00',
        level: i % 3 === 0 ? 'warn' : 'info',
        message: `msg-${i}`
      }
      state = appReducer(state, { type: 'event', event: entry })
    }
    expect(state.logs).toHaveLength(MAX_LOGS)
    expect(state.logs[0].message).toBe('msg-35')
    expect(state.logs[MAX_LOGS - 1].message).toBe(`msg-${total - 1}`)
  })

  it('updates game selection and clamps rounds only while idle', () => {
    let state = readyState(HELLO_MULTI)

    state = appReducer(state, { type: 'select_game', gameId: 'snake' })
    expect(state.selectedGameId).toBe('snake')
    expect(getSelectedRounds(state)).toBe(10)

    state = appReducer(state, { type: 'step_rounds', gameId: 'snake', delta: -15 })
    expect(getSelectedRounds(state)).toBe(1)

    state = appReducer(state, { type: 'step_rounds', gameId: 'snake', delta: 99 })
    expect(getSelectedRounds(state)).toBe(50)

    state = appReducer(state, { type: 'set_rounds', gameId: 'snake', rounds: 25 })
    expect(getSelectedRounds(state)).toBe(25)

    state = appReducer(state, { type: 'set_rounds', gameId: 'snake', rounds: Number.NaN })
    expect(getSelectedRounds(state)).toBe(25)

    // Busy locks game switching and rounds mutation
    state = appReducer(state, {
      type: 'event',
      event: { type: 'run', state: 'running', gameId: 'snake', summary: '运行中' }
    })
    expect(appReducer(state, { type: 'select_game', gameId: 'mach25' }).selectedGameId).toBe('snake')
    expect(appReducer(state, { type: 'step_rounds', gameId: 'snake', delta: 5 }).roundsByGame.snake).toBe(25)
  })

  it('hydrates from main process snapshot and handles crash & update events', () => {
    const snapshot: BackendSnapshot = {
      hello: HELLO_SINGLE,
      checks: CHECKS_OK,
      run: { type: 'run', state: 'running', gameId: 'mach25', summary: '第 2 局' },
      progress: [{ label: '成就', done: 5, total: 30 }],
      update: {
        type: 'update',
        state: 'available',
        version: '0.3.0',
        canInstall: true,
        message: '发现新版本 v0.3.0'
      },
      logs: [{ type: 'log', time: '12:01:00', level: 'info', message: '已就绪' }],
      crashed: null
    }

    let state = appReducer(initialAppState, { type: 'hydrate', snapshot })
    expect(state.hydrated).toBe(true)
    expect(state.selectedGameId).toBe('mach25')
    expect(state.progress).toEqual([{ label: '成就', done: 5, total: 30 }])
    expect(state.update?.version).toBe('0.3.0')

    state = appReducer(state, {
      type: 'event',
      event: {
        type: 'backend_crashed',
        crash: { exitCode: 1, signal: null, stderrTail: ['Traceback...', 'RuntimeError: boom'] }
      }
    })
    expect(state.crashed?.exitCode).toBe(1)
    expect(canStartRun(state)).toBe(false)
  })

  it('clamps round numbers cleanly', () => {
    expect(clampRounds(0, 1, 200)).toBe(1)
    expect(clampRounds(250, 1, 200)).toBe(200)
    expect(clampRounds(42.6, 1, 200)).toBe(43)
  })
})
