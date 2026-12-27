import { appendFileSync, mkdirSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import readline from 'node:readline'

const scenario = process.env.FAKE_SCENARIO || 'happy-path'
const commandLogFile = process.env.FAKE_COMMAND_LOG || ''
const logDir = process.env.FAKE_LOG_DIR || path.join(tmpdir(), 'zzz-arcade-fake-logs')
mkdirSync(logDir, { recursive: true })

// Verify --client-pid argument per protocol v1
const pidFlagIndex = process.argv.indexOf('--client-pid')
if (pidFlagIndex === -1 || !/^\d+$/.test(process.argv[pidFlagIndex + 1] || '')) {
  process.stderr.write('Missing or invalid --client-pid argument\n')
  process.exit(2)
}

const MACH25_NAMES = { zh: '25 马赫', en: 'Mach 25', ja: 'マッハ25', ko: '25마하' }
const languageFlagIndex = process.argv.indexOf('--language')
const mach25Name = MACH25_NAMES[process.argv[languageFlagIndex + 1]]
if (languageFlagIndex === -1 || !mach25Name) {
  process.stderr.write('Missing or invalid --language argument\n')
  process.exit(2)
}

const GAMES = [
  {
    id: 'mach25',
    name: mach25Name,
    subtitle: '全成就自动游玩 · 5 车 30 项成就',
    description: '自动扫描成就页、排局选车、赛道避障拾取并领取「25 马赫」成就奖励。',
    supportedPages: '电玩店卡带 / 开始游戏 / 选车 / 成就 / 结算页',
    defaultRounds: 80,
    minRounds: 1,
    maxRounds: 200
  }
]

function toAsciiJson(obj) {
  return JSON.stringify(obj).replace(/[^\x00-\x7f]/g, (ch) => {
    return '\\u' + ch.charCodeAt(0).toString(16).padStart(4, '0')
  })
}

function emit(event) {
  process.stdout.write(`${toAsciiJson(event)}\n`)
}

function nowTime() {
  const d = new Date()
  const p = (n) => String(n).padStart(2, '0')
  return `${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`
}

function emitLog(level, message, time = nowTime()) {
  emit({ type: 'log', time, level, message })
}

let runState = 'idle'
let activeTimers = []
let updateState = 'latest'
let updateCanInstall = false
let installingSent = false
let logBurstIndex = 0

function clearActiveTimers() {
  for (const t of activeTimers) clearTimeout(t)
  activeTimers = []
}

function schedule(fn, ms) {
  const t = setTimeout(fn, ms)
  activeTimers.push(t)
  return t
}

function isBusy() {
  return runState === 'armed' || runState === 'running'
}

// ── Initial handshake ───────────────────────────────────

emit({
  type: 'hello',
  protocol: 1,
  version: '0.2.0',
  logDir,
  games: GAMES
})

if (scenario === 'not-ready') {
  emit({
    type: 'checks',
    admin: { state: 'fail', text: '未获取管理员权限' },
    ocr: { state: 'loading', text: '加载中' },
    window: { state: 'fail', text: '未检测到国服《绝区零》窗口' }
  })
} else if (scenario === 'not-ready-ocr-fail') {
  emit({
    type: 'checks',
    admin: { state: 'ok', text: '已获取' },
    ocr: { state: 'fail', text: 'ONNX 模型文件校验失败' },
    window: { state: 'ok', text: '已检测到《绝区零》 1920×1080 · 主屏 16:9' }
  })
} else {
  emit({
    type: 'checks',
    admin: { state: 'ok', text: '已获取' },
    ocr: { state: 'ok', text: 'PP-OCRv6 已加载' },
    window: { state: 'ok', text: '已检测到《绝区零》 1920×1080 · 主屏 16:9' }
  })
}

emit({
  type: 'run',
  state: 'idle',
  gameId: null,
  summary: '等待启动'
})

if (scenario === 'update-available') {
  updateState = 'available'
  updateCanInstall = true
  emit({
    type: 'update',
    state: 'available',
    version: '0.3.0',
    canInstall: true,
    message: '发现新版本 v0.3.0'
  })
} else {
  emit({
    type: 'update',
    state: 'latest',
    version: null,
    canInstall: false,
    message: '已是最新'
  })
}

emitLog('info', '绝区零电玩店 v0.2.0 已就绪。', '12:59:36')
if (scenario === 'not-ready') {
  emitLog('warn', '未获取管理员权限，请右键以管理员身份运行。', '12:59:37')
  emitLog('info', '正在加载本地 OCR 模型（PP-OCRv6）…', '12:59:38')
} else if (scenario === 'not-ready-ocr-fail') {
  emitLog('error', '本地 OCR 模型加载失败：ONNX 模型文件校验失败', '12:59:38')
} else {
  emitLog('info', '本地 OCR 模型加载完成。', '12:59:38')
}

if (scenario === 'log-stream') {
  for (let i = 1; i <= 40; i++) {
    const level = i % 11 === 0 ? 'error' : i % 5 === 0 ? 'warn' : 'info'
    const text =
      level === 'error'
        ? `第 ${i} 条：窗口抓帧超时，正在重试`
        : level === 'warn'
          ? `第 ${i} 条：检测到轻微掉帧，已自动同步`
          : `第 ${i} 条：赛道分段 ${i} 轨迹校验通过`
    emitLog(level, text, `13:00:${String(i % 60).padStart(2, '0')}`)
  }
}

if (scenario === 'crash') {
  schedule(() => {
    process.stderr.write('Traceback (most recent call last):\n')
    process.stderr.write('  File "src/zzz_arcade/backend/__main__.py", line 42, in main\n')
    process.stderr.write('    run_backend_loop()\n')
    process.stderr.write('  File "src/zzz_arcade/core/ocr.py", line 88, in load_model\n')
    process.stderr.write('RuntimeError: CUDA/DirectML provider failed to initialize (0x887A0005)\n')
    process.exit(1)
  }, 250)
}

// ── Command loop ────────────────────────────────────────

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity })

rl.on('line', (line) => {
  const trimmed = line.trim()
  if (!trimmed) return

  let cmd
  try {
    cmd = JSON.parse(trimmed)
  } catch (err) {
    process.stderr.write(`Protocol error: invalid JSON: ${err.message}\n`)
    process.exit(2)
  }

  if (typeof cmd !== 'object' || cmd === null || typeof cmd.type !== 'string') {
    process.stderr.write('Protocol error: command must be an object with string type\n')
    process.exit(2)
  }

  if (commandLogFile) {
    appendFileSync(commandLogFile, `${JSON.stringify(cmd)}\n`, 'utf8')
  }

  switch (cmd.type) {
    case 'start': {
      const game = GAMES.find((g) => g.id === cmd.gameId)
      if (
        !game ||
        typeof cmd.rounds !== 'number' ||
        !Number.isInteger(cmd.rounds) ||
        cmd.rounds < game.minRounds ||
        cmd.rounds > game.maxRounds
      ) {
        process.stderr.write(`Protocol error: invalid start args: ${trimmed}\n`)
        process.exit(2)
      }
      if (isBusy()) {
        emitLog('warn', '当前正在运行，已忽略重复启动请求。')
        return
      }

      clearActiveTimers()
      emit({ type: 'progress_reset' })
      runState = 'armed'
      emit({
        type: 'run',
        state: 'armed',
        gameId: game.id,
        summary: '等待切入《绝区零》前台后按 F9 开始（F10 取消）'
      })
      emitLog('info', `已进入待命（上限 ${cmd.rounds} 局）：请切到游戏按 F9 开始。`)

      if (scenario === 'hold-armed') {
        return
      }

      const armMs = Number(process.env.FAKE_ARM_MS || 350)
      schedule(() => {
        if (runState !== 'armed') return
        runState = 'running'
        emitLog('info', '收到 F9，启动 25 马赫自动化。')
        emit({
          type: 'run',
          state: 'running',
          gameId: game.id,
          summary: '第 1 局 · 涡喷出租车 · 竞速'
        })
        emit({ type: 'progress', label: '成就', done: 12, total: 30 })
        emit({ type: 'progress', label: '局数', done: 1, total: cmd.rounds })

        if (scenario === 'hold-running') {
          schedule(() => {
            if (runState !== 'running') return
            emit({
              type: 'run',
              state: 'running',
              gameId: game.id,
              summary: '第 3 局 · 微缩飞碟 · 零道具'
            })
            emit({ type: 'progress', label: '成就', done: 18, total: 30 })
            emit({ type: 'progress', label: '局数', done: 3, total: cmd.rounds })
            emitLog('info', '第 3 局 微缩飞碟 零道具 已核对成就 18/30。')
          }, 120)
          return
        }

        if (scenario === 'run-error') {
          schedule(() => {
            if (runState !== 'running') return
            emit({ type: 'progress', label: '成就', done: 14, total: 30 })
            emit({ type: 'progress', label: '局数', done: 2, total: cmd.rounds })
            emitLog('error', '异常：RuntimeError: DXGI 抓帧句柄失效，请检查游戏是否全屏独占')
            runState = 'error'
            emit({
              type: 'run',
              state: 'error',
              gameId: game.id,
              summary: 'RuntimeError: DXGI 抓帧句柄失效，请检查游戏是否全屏独占'
            })
          }, 220)
          return
        }

        schedule(() => {
          if (runState !== 'running') return
          emit({
            type: 'run',
            state: 'running',
            gameId: game.id,
            summary: '第 2 局 · 微缩飞碟 · 零道具'
          })
          emit({ type: 'progress', label: '成就', done: 24, total: 30 })
          emit({ type: 'progress', label: '局数', done: 2, total: cmd.rounds })
          emitLog('info', '第 2 局完成，已核对成就 24/30。')
        }, 250)

        schedule(() => {
          if (runState !== 'running') return
          emit({ type: 'progress', label: '成就', done: 30, total: 30 })
          emitLog('info', '已复核 30/30。')
          runState = 'done'
          emit({
            type: 'run',
            state: 'done',
            gameId: game.id,
            summary: '已复核 30/30 全部完成'
          })
        }, 550)
      }, armMs)
      break
    }

    case 'stop': {
      if (!isBusy()) return
      clearActiveTimers()
      const wasArmed = runState === 'armed'
      emitLog('warn', '已请求停止，等待当前操作安全结束…')
      runState = 'stopped'
      emit({
        type: 'run',
        state: 'stopped',
        gameId: 'mach25',
        summary: wasArmed ? '已取消待命' : 'F10 或用户手动停止'
      })
      break
    }

    case 'check_update': {
      if (scenario === 'log-stream') {
        logBurstIndex += 1
        for (let i = 1; i <= 8; i++) {
          emitLog('info', `实时日志批次 ${logBurstIndex}-${i}：赛道状态正常`)
        }
        return
      }
      if (isBusy()) {
        emitLog('warn', '运行中无法检查更新。')
        return
      }
      emit({
        type: 'update',
        state: 'checking',
        version: null,
        canInstall: false,
        message: '检查更新中'
      })
      schedule(() => {
        emit({
          type: 'update',
          state: 'latest',
          version: null,
          canInstall: false,
          message: '已是最新'
        })
      }, 150)
      break
    }

    case 'install_update': {
      if (isBusy() || updateState !== 'available' || !updateCanInstall) {
        emitLog('warn', '当前无法安装更新。')
        return
      }
      updateState = 'downloading'
      updateCanInstall = false
      emit({
        type: 'update',
        state: 'downloading',
        version: '0.3.0',
        canInstall: false,
        message: '正在下载并校验…'
      })
      emitLog('info', '正在下载 v0.3.0 安装包并校验 SHA-256…')

      schedule(() => {
        updateState = 'installing'
        installingSent = true
        emit({
          type: 'update',
          state: 'installing',
          version: '0.3.0',
          canInstall: false,
          message: '即将关闭并安装，完成后自动重启'
        })
        emitLog('info', '安装包校验通过，正在关闭程序以完成更新。')
      }, 450)
      break
    }

    case 'shutdown': {
      clearActiveTimers()
      process.exit(0)
      break
    }

    default:
      process.stderr.write(`Protocol error: unknown command type ${cmd.type}\n`)
      process.exit(2)
  }
})

rl.on('close', () => {
  clearActiveTimers()
  process.exit(0)
})
