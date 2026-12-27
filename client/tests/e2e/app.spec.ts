import { mkdirSync, mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { _electron as electron, expect, test, type ElectronApplication, type Page } from '@playwright/test'

const CLIENT_DIR = path.resolve(__dirname, '../..')
const FAKE_BACKEND = path.resolve(__dirname, 'fake-backend.mjs')
const SCREENS_DIR = path.resolve(CLIENT_DIR, 'test-results/screens')
const CMD_LOG_DIR = path.resolve(CLIENT_DIR, 'test-results/cmd-logs')

mkdirSync(SCREENS_DIR, { recursive: true })
mkdirSync(CMD_LOG_DIR, { recursive: true })

interface AppHandle {
  app: ElectronApplication
  page: Page
  consoleErrors: string[]
  pageErrors: string[]
  cmdLogFile: string
  userDataDir: string
}

async function launchApp(
  scenario: string,
  extraEnv: Record<string, string> = {},
  locale = 'zh-CN',
  userDataDir = mkdtempSync(path.join(tmpdir(), 'zzz-arcade-e2e-'))
): Promise<AppHandle> {
  const cmdLogFile = path.join(CMD_LOG_DIR, `${scenario}-${Date.now()}.jsonl`)
  rmSync(cmdLogFile, { force: true })

  const env: Record<string, string> = {}
  for (const [k, v] of Object.entries(process.env)) {
    if (v !== undefined) env[k] = v
  }
  env.ZZZ_ARCADE_BACKEND = JSON.stringify([process.execPath, FAKE_BACKEND])
  env.FAKE_SCENARIO = scenario
  env.FAKE_COMMAND_LOG = cmdLogFile
  Object.assign(env, extraEnv)

  const app = await electron.launch({
    args: ['--no-sandbox', `--lang=${locale}`, `--user-data-dir=${userDataDir}`, CLIENT_DIR],
    env
  })

  const page = await app.firstWindow()
  const consoleErrors: string[] = []
  const pageErrors: string[] = []

  page.on('console', (msg) => {
    if (msg.type() === 'error') {
      consoleErrors.push(msg.text())
    }
  })
  page.on('pageerror', (err) => {
    pageErrors.push(String(err))
  })

  await page.waitForLoadState('domcontentloaded')
  await expect(page.locator('.app-shell')).toBeVisible()
  return { app, page, consoleErrors, pageErrors, cmdLogFile, userDataDir }
}

async function closeApp(handle: AppHandle, keepUserData = false): Promise<void> {
  expect(handle.consoleErrors, `console errors: ${handle.consoleErrors.join('; ')}`).toEqual([])
  expect(handle.pageErrors, `page errors: ${handle.pageErrors.join('; ')}`).toEqual([])
  await handle.app.close()
  rmSync(handle.cmdLogFile, { force: true })
  if (!keepUserData) rmSync(handle.userDataDir, { recursive: true, force: true })
}

async function captureVisibleRects(page: Page): Promise<Array<{ id: string; x: number; y: number; w: number; h: number }>> {
  return page.evaluate(() => {
    const results: Array<{ id: string; x: number; y: number; w: number; h: number }> = []
    const all = document.querySelectorAll('body *')
    all.forEach((el, idx) => {
      const style = window.getComputedStyle(el)
      if (style.display === 'none' || style.visibility === 'hidden') return
      const rect = el.getBoundingClientRect()
      if (rect.width === 0 || rect.height === 0) return
      results.push({
        id: `${idx}:${el.tagName.toLowerCase()}.${typeof el.className === 'string' ? el.className : ''}`,
        x: Math.round(rect.x * 10) / 10,
        y: Math.round(rect.y * 10) / 10,
        w: Math.round(rect.width * 10) / 10,
        h: Math.round(rect.height * 10) / 10
      })
    })
    return results
  })
}

async function assertHoverStability(page: Page, stateLabel: string): Promise<void> {
  await page.mouse.move(4, 4)
  await page.waitForTimeout(30)

  const baseline = await captureVisibleRects(page)
  expect(baseline.length, `expected visible elements in state ${stateLabel}`).toBeGreaterThan(5)

  const assertNoShift = async (stepDesc: string): Promise<void> => {
    const current = await captureVisibleRects(page)
    expect(current.length, `[${stateLabel} @ ${stepDesc}] visible element count shifted`).toBe(
      baseline.length
    )
    for (let i = 0; i < baseline.length; i++) {
      const a = baseline[i]
      const b = current[i]
      const dx = Math.abs(a.x - b.x)
      const dy = Math.abs(a.y - b.y)
      const dw = Math.abs(a.w - b.w)
      const dh = Math.abs(a.h - b.h)
      if (dx > 0.2 || dy > 0.2 || dw > 0.2 || dh > 0.2) {
        throw new Error(
          `[${stateLabel} @ ${stepDesc}] layout shift on ${a.id}: ` +
            `before=(${a.x},${a.y},${a.w}x${a.h}) after=(${b.x},${b.y},${b.w}x${b.h})`
        )
      }
    }
  }

  // 1. Hover over every visible interactive element
  const interactiveBoxes = await page.evaluate(() => {
    const nodes = document.querySelectorAll('button, input, a, [role="tab"], [role="button"]')
    const boxes: Array<{ label: string; cx: number; cy: number }> = []
    for (const el of nodes) {
      const rect = el.getBoundingClientRect()
      if (rect.width <= 0 || rect.height <= 0) continue
      boxes.push({
        label: el.textContent?.trim() || el.getAttribute('aria-label') || el.tagName,
        cx: rect.x + rect.width / 2,
        cy: rect.y + rect.height / 2
      })
    }
    return boxes
  })

  for (const box of interactiveBoxes) {
    await page.mouse.move(box.cx, box.cy)
    await page.waitForTimeout(20)
    await assertNoShift(`hover(${box.label})`)
  }

  // 2. Sweep across a full window grid
  const viewport = await page.evaluate(() => ({ w: window.innerWidth, h: window.innerHeight }))
  const cols = 6
  const rows = 4
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const x = Math.round(((c + 0.5) / cols) * viewport.w)
      const y = Math.round(((r + 0.5) / rows) * viewport.h)
      await page.mouse.move(x, y)
      await page.waitForTimeout(10)
      await assertNoShift(`grid(${x},${y})`)
    }
  }

  // Reset cursor away from interactive controls before taking screenshots
  await page.mouse.move(4, 4)
  await page.waitForTimeout(20)
}

async function saveScreen(page: Page, filename: string): Promise<void> {
  await page.mouse.move(4, 4)
  await page.waitForTimeout(40)
  await page.screenshot({ path: path.join(SCREENS_DIR, filename) })
}

test('ready -> armed -> running (progress) -> done -> restart directly, plus rounds stepper & screenshots', async () => {
  const handle = await launchApp('happy-path', { FAKE_ARM_MS: '500' })
  const { page } = handle

  try {
    await expect(page.getByTestId('ready-view')).toBeVisible()
    await expect(page.getByRole('heading', { name: '准备就绪' })).toBeVisible()
    await expect(page.locator('.brand-name')).toHaveText('绝区零电玩店')
    // Single game must not show segmented selector
    await expect(page.locator('.segmented')).toHaveCount(0)

    const winSize = await handle.app.evaluate(({ BrowserWindow }) => {
      const win = BrowserWindow.getAllWindows()[0]
      return win.getSize()
    })
    expect(winSize).toEqual([1000, 680])

    const order = await page.evaluate(() => {
      const rounds = document.querySelector('.rounds-panel')!.getBoundingClientRect()
      const start = document.querySelector('[data-testid="start-btn"]')!.getBoundingClientRect()
      const hint = document.querySelector('.start-hint')!.getBoundingClientRect()
      const pages = document.querySelector('.supported-pages')!.getBoundingClientRect()
      return { roundsTop: rounds.top, startTop: start.top, hintTop: hint.top, pagesTop: pages.top }
    })
    expect(order.roundsTop).toBeLessThan(order.startTop)
    expect(order.startTop).toBeLessThan(order.hintTop)
    expect(order.hintTop).toBeLessThan(order.pagesTop)

    await assertHoverStability(page, 'ready')
    await saveScreen(page, '01-ready.png')

    // Rounds stepper: +/-5, direct input, clamping to [1, 200]
    const input = page.getByTestId('rounds-input')
    await expect(input).toHaveValue('80')

    await page.getByTestId('rounds-inc').click()
    await expect(input).toHaveValue('85')

    await page.getByTestId('rounds-dec').click()
    await page.getByTestId('rounds-dec').click()
    await expect(input).toHaveValue('75')

    // Direct input over max clamps to 200
    await input.fill('999')
    await input.blur()
    await expect(input).toHaveValue('200')
    await expect(page.getByTestId('rounds-inc')).toBeDisabled()

    // Direct input below min clamps to 1
    await input.fill('0')
    await input.blur()
    await expect(input).toHaveValue('1')
    await expect(page.getByTestId('rounds-dec')).toBeDisabled()

    // Set specific rounds and verify start command carries exact value
    await input.fill('45')
    await input.blur()
    await expect(input).toHaveValue('45')
    await expect(page.getByTestId('rounds-desc')).toContainText('最多 45 局')

    // Start -> Armed -> Running -> Done
    await page.getByTestId('start-btn').click()
    await expect(page.getByTestId('armed-view')).toBeVisible()
    await expect(page.getByText('切到游戏，按 F9 开始')).toBeVisible()

    await expect(page.getByTestId('running-view')).toBeVisible()
    await expect(page.getByTestId('progress-成就')).toBeVisible()
    await expect(page.getByTestId('progress-局数')).toBeVisible()
    await expect(page.getByTestId('progress-局数')).toContainText('/45')

    // Done state preserves progress and lets user start again immediately
    await expect(page.getByTestId('result-banner')).toBeVisible()
    await expect(page.getByTestId('result-banner')).toContainText('已复核 30/30 全部完成')
    await expect(page.getByTestId('progress-成就')).toContainText('30/30')
    await expect(page.getByTestId('start-btn')).toBeEnabled()

    await assertHoverStability(page, 'done')
    await saveScreen(page, '05-done.png')

    // Verify start command payload recorded by fake backend
    const cmds = readFileSync(handle.cmdLogFile, 'utf8')
      .trim()
      .split('\n')
      .map((line) => JSON.parse(line))
    expect(cmds[0]).toEqual({ type: 'start', gameId: 'mach25', rounds: 45 })

    // Restart directly without any "back" button
    await page.getByTestId('start-btn').click()
    await expect(page.getByTestId('armed-view')).toBeVisible()
    await page.getByTestId('cancel-btn').click()
    await expect(page.getByTestId('result-banner')).toContainText('已停止')
  } finally {
    await closeApp(handle)
  }
})

test('armed view screenshot, hover stability, and Esc cancel', async () => {
  const handle = await launchApp('hold-armed')
  const { page } = handle

  try {
    await expect(page.getByTestId('ready-view')).toBeVisible()
    await page.getByTestId('start-btn').click()
    await expect(page.getByTestId('armed-view')).toBeVisible()

    await assertHoverStability(page, 'armed')
    await saveScreen(page, '03-armed.png')

    // Esc cancels armed state
    await page.keyboard.press('Escape')
    await expect(page.getByTestId('result-banner')).toContainText('已停止')
    await expect(page.getByTestId('start-btn')).toBeEnabled()
  } finally {
    await closeApp(handle)
  }
})

test('running view stop button, Esc stop, hover stability, and screenshots', async () => {
  const handle = await launchApp('hold-running', { FAKE_ARM_MS: '120' })
  const { page } = handle

  try {
    await expect(page.getByTestId('ready-view')).toBeVisible()
    await page.getByTestId('start-btn').click()
    await expect(page.getByTestId('running-view')).toBeVisible()
    await expect(page.getByTestId('run-summary')).toContainText('第 3 局 · 微缩飞碟 · 零道具')
    await expect(page.getByTestId('progress-成就')).toContainText('18/30')
    await expect(page.getByTestId('progress-局数')).toContainText('3/80')

    // Verify progress order: achievements first, then rounds
    const labels = await page.locator('.progress-label').allTextContents()
    expect(labels).toEqual(['成就', '局数'])

    await assertHoverStability(page, 'running')
    await saveScreen(page, '04-running.png')

    // Stop via stop button
    await page.getByTestId('stop-btn').click()
    await expect(page.getByTestId('result-banner')).toContainText('已停止')
    await expect(page.getByTestId('result-banner')).toContainText('F10 或用户手动停止')

    await assertHoverStability(page, 'stopped')
    await saveScreen(page, '06-stopped.png')

    // Start again and stop via Esc while running
    await page.getByTestId('start-btn').click()
    await expect(page.getByTestId('running-view')).toBeVisible()
    await page.keyboard.press('Escape')
    await expect(page.getByTestId('result-banner')).toContainText('已停止')
  } finally {
    await closeApp(handle)
  }
})

test('not-ready disables start button with clear reasons and excludes ocr loading', async () => {
  const handle = await launchApp('not-ready')
  const { page } = handle

  try {
    await expect(page.getByTestId('not-ready-view')).toBeVisible()
    await expect(page.getByText('还差 2 项准备')).toBeVisible()
    await expect(page.getByText('右键以管理员身份运行')).toBeVisible()
    await expect(page.getByText('打开《绝区零》放到主屏，16:9 且 ≥1280×720')).toBeVisible()
    await expect(page.getByTestId('start-btn')).toBeDisabled()
    await expect(page.getByTestId('start-disabled-reason')).toContainText('管理员权限')
    await expect(page.getByTestId('check-ocr')).toContainText('加载中')

    await assertHoverStability(page, 'not-ready')
    await saveScreen(page, '02-not-ready.png')
  } finally {
    await closeApp(handle)
  }
})

test('run error displays error banner with log dir action and allows retry', async () => {
  const handle = await launchApp('run-error', { FAKE_ARM_MS: '100' })
  const { page } = handle

  try {
    await expect(page.getByTestId('ready-view')).toBeVisible()
    await page.getByTestId('start-btn').click()
    await expect(page.getByTestId('result-banner')).toContainText('运行出错')
    await expect(page.getByTestId('result-banner')).toContainText('DXGI 抓帧句柄失效')
    await expect(page.getByTestId('result-banner').getByRole('button', { name: '打开日志目录' })).toBeVisible()
    await expect(page.getByTestId('start-btn')).toBeEnabled()

    await assertHoverStability(page, 'error')
    await saveScreen(page, '07-error.png')
  } finally {
    await closeApp(handle)
  }
})

test('update available banner transitions downloading -> installing and quits app', async () => {
  const handle = await launchApp('update-available')
  const { app, page } = handle

  await expect(page.getByTestId('update-banner')).toBeVisible()
  await expect(page.getByTestId('update-banner')).toContainText('发现新版本 v0.3.0')

  await assertHoverStability(page, 'update-available')
  await saveScreen(page, '08-update-available.png')

  const closePromise = app.waitForEvent('close')

  await page.getByRole('button', { name: '立即更新' }).click()
  await expect(page.getByTestId('update-banner')).toContainText('正在下载并校验…')
  await expect(page.getByTestId('update-banner')).toContainText('即将关闭并安装，完成后自动重启')

  await closePromise
  rmSync(handle.cmdLogFile, { force: true })
  rmSync(handle.userDataDir, { recursive: true, force: true })
  expect(handle.consoleErrors).toEqual([])
  expect(handle.pageErrors).toEqual([])
})

test('backend crash displays crash view with exit code and stderr tail', async () => {
  const handle = await launchApp('crash')
  const { page } = handle

  try {
    await expect(page.getByTestId('crash-view')).toBeVisible()
    await expect(page.getByTestId('crash-exit-code')).toContainText('退出码：1')
    await expect(page.getByTestId('crash-stderr')).toContainText('RuntimeError: CUDA/DirectML provider failed')
    await expect(page.getByTestId('relaunch-btn')).toBeVisible()
    await expect(page.getByTestId('crash-log-dir-btn')).toBeEnabled()

    await assertHoverStability(page, 'crash')
    await saveScreen(page, '09-crash.png')
  } finally {
    await closeApp(handle)
  }
})

test('log drawer expands, collapses, auto-scrolls at bottom, and stays put when scrolled up', async () => {
  const handle = await launchApp('log-stream')
  const { page } = handle

  try {
    await expect(page.getByTestId('ready-view')).toBeVisible()
    // Collapsed by default with 1-line preview
    await expect(page.getByTestId('log-list')).toHaveCount(0)
    await expect(page.getByTestId('log-preview')).toContainText('第 40 条')

    // Expand
    await page.getByTestId('log-toggle').click()
    const list = page.getByTestId('log-list')
    await expect(list).toBeVisible()

    // Should start scrolled to bottom
    const isAtBottom = async (): Promise<boolean> =>
      list.evaluate((el) => el.scrollHeight - el.scrollTop - el.clientHeight <= 24)
    expect(await isAtBottom()).toBe(true)

    await assertHoverStability(page, 'log-expanded')
    await saveScreen(page, '10-log-expanded.png')

    // Trigger live logs while at bottom -> stays auto-followed at bottom
    await page.getByRole('button', { name: '已是最新' }).click()
    await expect(list).toContainText('实时日志批次 1-8')
    expect(await isAtBottom()).toBe(true)

    // Scroll up near top -> new logs must NOT pull scroll position back down
    await list.evaluate((el) => {
      el.scrollTop = 20
      el.dispatchEvent(new Event('scroll'))
    })
    await page.waitForTimeout(30)
    const topBefore = await list.evaluate((el) => el.scrollTop)
    expect(topBefore).toBeLessThan(60)

    await page.getByRole('button', { name: '已是最新' }).click()
    await expect(list).toContainText('实时日志批次 2-8')
    const topAfter = await list.evaluate((el) => el.scrollTop)
    expect(topAfter).toBe(topBefore)

    // Collapse
    await page.getByTestId('log-toggle').click()
    await expect(page.getByTestId('log-list')).toHaveCount(0)
    await expect(page.getByTestId('log-preview')).toContainText('实时日志批次 2-8')
  } finally {
    await closeApp(handle)
  }
})

test('minimum window size 860x600 stacks layout cleanly with zero hover shift', async () => {
  const handle = await launchApp('happy-path')
  const { app, page } = handle

  try {
    await expect(page.getByTestId('ready-view')).toBeVisible()
    await app.evaluate(({ BrowserWindow }) => {
      const win = BrowserWindow.getAllWindows()[0]
      win.setSize(860, 600)
    })
    await page.waitForTimeout(150)

    const size = await page.evaluate(() => ({ w: window.innerWidth, h: window.innerHeight }))
    expect(size.w).toBeLessThanOrEqual(860)
    expect(size.h).toBeLessThanOrEqual(600)

    // Readiness panel should be stacked below MainCard at 860px width
    const layout = await page.evaluate(() => {
      const main = document.querySelector('[data-testid="main-card"]')?.getBoundingClientRect()
      const panel = document.querySelector('[data-testid="readiness-panel"]')?.getBoundingClientRect()
      return { main, panel }
    })
    expect(layout.main).toBeTruthy()
    expect(layout.panel).toBeTruthy()
    expect(layout.panel!.top).toBeGreaterThanOrEqual(layout.main!.bottom - 1)

    await assertHoverStability(page, 'narrow-860x600')
    await saveScreen(page, '11-narrow-860x600.png')
  } finally {
    await closeApp(handle)
  }
})

test('interface follows the system language, switches on demand and remembers the choice', async () => {
  let handle = await launchApp('happy-path', {}, 'ja-JP')
  const { userDataDir } = handle
  const languageSelect = () => handle.page.getByTestId('language-select')
  const windowTitle = () =>
    handle.app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0].getTitle())

  try {
    await expect(languageSelect()).toHaveValue('ja')
    await expect(handle.page.getByTestId('start-btn')).toContainText('開始')
    await expect(handle.page.locator('.app-header')).toContainText('マッハ25')

    for (const [language, htmlLang, start, game, title] of [
      ['ko', 'ko', '시작', '25마하', 'ZZZ Arcade'],
      ['zh', 'zh-CN', '开始', '25 马赫', '绝区零电玩店'],
      ['en', 'en', 'Start', 'Mach 25', 'ZZZ Arcade']
    ]) {
      await languageSelect().selectOption(language)
      await expect(handle.page.getByTestId('start-btn')).toContainText(start)
      await expect(handle.page.locator('.app-header')).toContainText(game)
      await expect(handle.page.locator('html')).toHaveAttribute('lang', htmlLang)
      await expect(languageSelect()).toHaveValue(language)
      await expect(languageSelect()).toBeEnabled()
      await expect.poll(windowTitle).toBe(title)
    }

    // Cannot be changed while running, since that would interrupt the game
    await handle.page.getByTestId('start-btn').click()
    await expect(languageSelect()).toBeDisabled()
    await expect(handle.page.getByTestId('result-banner')).toBeVisible()
    await expect(languageSelect()).toBeEnabled()
  } finally {
    await closeApp(handle, true)
  }

  handle = await launchApp('happy-path', {}, 'ja-JP', userDataDir)
  try {
    await expect(languageSelect()).toHaveValue('en')
    await expect(handle.page.getByTestId('start-btn')).toContainText('Start')
  } finally {
    await closeApp(handle)
  }
})
