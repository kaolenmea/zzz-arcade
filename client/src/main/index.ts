import { existsSync, readFileSync, writeFileSync } from 'node:fs'
import path from 'node:path'
import { app, BrowserWindow, dialog, ipcMain, Menu, session, shell } from 'electron'
import type { StreamEvent } from '@shared/protocol'
import { languageForLocale, STRINGS, type Language } from '@shared/strings'
import { BackendProcess } from './backend'
import { resolveBackendLaunchSpec } from './paths'

const PROD_CSP =
  "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; font-src 'self'; connect-src 'none'; base-uri 'none'; form-action 'none'"

let mainWindow: BrowserWindow | null = null
let backend: BackendProcess | null = null
let language: Language = 'zh'
let allowCloseWithoutPrompt = false
let backendShutdownDone = false

function sendEventToRenderer(seq: number, event: StreamEvent): void {
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.webContents.send('arcade:event', seq, event)
  }
}

function settingsFile(): string {
  return path.join(app.getPath('userData'), 'settings.json')
}

function loadLanguage(): Language {
  const file = settingsFile()
  if (!existsSync(file)) return languageForLocale(app.getLocale())
  return (JSON.parse(readFileSync(file, 'utf8')) as { language: Language }).language
}

function loadPage(win: BrowserWindow): void {
  if (process.env.ELECTRON_RENDERER_URL) {
    void win.loadURL(`${process.env.ELECTRON_RENDERER_URL}?language=${language}`)
  } else {
    void win.loadFile(path.join(__dirname, '../renderer/index.html'), { query: { language } })
  }
}

function startBackend(): void {
  const spec = resolveBackendLaunchSpec({
    isPackaged: app.isPackaged,
    resourcesPath: process.resourcesPath,
    appPath: app.getAppPath(),
    pid: process.pid,
    language,
    platform: process.platform,
    env: process.env
  })

  backend = new BackendProcess(
    spec,
    {
      onEvent: sendEventToRenderer,
      onInstallingUpdate: () => {
        allowCloseWithoutPrompt = true
        const activeBackend = backend
        const shutdownTask = activeBackend ? activeBackend.shutdown(3000) : Promise.resolve()
        const paintGrace = new Promise<void>((resolve) => setTimeout(resolve, 800))
        void Promise.all([shutdownTask, paintGrace]).finally(() => {
          backendShutdownDone = true
          app.quit()
        })
      }
    },
    STRINGS[language]
  )
  backend.start()
}

function createWindow(): BrowserWindow {
  const win = new BrowserWindow({
    width: 1000,
    height: 680,
    minWidth: 860,
    minHeight: 600,
    title: STRINGS[language].appName,
    backgroundColor: '#FFFFFF',
    show: false,
    autoHideMenuBar: true,
    ...(app.isPackaged ? {} : { icon: path.resolve(__dirname, '../../resources/icon.png') }),
    webPreferences: {
      preload: path.join(__dirname, '../preload/index.js'),
      contextIsolation: true,
      sandbox: true,
      nodeIntegration: false
    }
  })

  win.removeMenu()

  win.once('ready-to-show', () => {
    win.show()
  })

  win.webContents.setWindowOpenHandler(() => ({ action: 'deny' }))
  win.webContents.on('will-navigate', (event, url) => {
    const devUrl = process.env.ELECTRON_RENDERER_URL
    if (devUrl && url.startsWith(devUrl)) return
    event.preventDefault()
  })

  win.on('close', (event) => {
    if (allowCloseWithoutPrompt || !backend?.isBusy()) {
      return
    }
    event.preventDefault()
    const strings = STRINGS[language]
    void dialog
      .showMessageBox(win, {
        type: 'warning',
        title: strings.appName,
        message: strings.quitWhileRunning,
        buttons: [strings.quitAnyway, strings.cancel],
        defaultId: 1,
        cancelId: 1,
        noLink: true
      })
      .then(({ response }) => {
        if (response === 0) {
          allowCloseWithoutPrompt = true
          win.close()
        }
      })
  })

  win.on('closed', () => {
    mainWindow = null
  })

  loadPage(win)

  return win
}

function registerIpc(): void {
  ipcMain.handle('arcade:get-snapshot', () => {
    if (!backend) {
      throw new Error('The backend has not been initialized')
    }
    return backend.getSequencedSnapshot()
  })

  ipcMain.handle('arcade:send', (_event, command: unknown) => {
    if (!backend) {
      throw new Error('The backend has not been initialized')
    }
    backend.sendRendererCommand(command)
  })

  ipcMain.handle('arcade:open-log-dir', async () => {
    const logDir = backend?.getLogDir()
    if (!logDir) {
      throw new Error(STRINGS[language].logDirNotReady)
    }
    const err = await shell.openPath(logDir)
    if (err) {
      throw new Error(STRINGS[language].openLogDirFailed(err))
    }
  })

  ipcMain.handle('arcade:relaunch', () => {
    allowCloseWithoutPrompt = true
    app.relaunch()
    app.exit(0)
  })

  // The language cannot change once the backend is running, so replace the whole backend and let
  // the page load its state from the new one
  ipcMain.handle('arcade:set-language', async (_event, next: Language) => {
    writeFileSync(settingsFile(), JSON.stringify({ language: next }))
    language = next
    await backend?.shutdown(3000)
    startBackend()
    if (mainWindow) loadPage(mainWindow)
  })
}

const gotSingleInstanceLock = app.requestSingleInstanceLock()

if (!gotSingleInstanceLock) {
  app.quit()
} else {
  app.on('second-instance', () => {
    if (!mainWindow) return
    if (mainWindow.isMinimized()) {
      mainWindow.restore()
    }
    mainWindow.focus()
  })

  app.on('before-quit', (event) => {
    if (backendShutdownDone || !backend || backend.hasExited()) {
      backendShutdownDone = true
      return
    }
    event.preventDefault()
    void backend.shutdown(3000).finally(() => {
      backendShutdownDone = true
      allowCloseWithoutPrompt = true
      app.quit()
    })
  })

  app.on('window-all-closed', () => {
    app.quit()
  })

  void app.whenReady().then(() => {
    Menu.setApplicationMenu(null)

    if (!process.env.ELECTRON_RENDERER_URL) {
      session.defaultSession.webRequest.onHeadersReceived((details, callback) => {
        callback({
          responseHeaders: {
            ...details.responseHeaders,
            'Content-Security-Policy': [PROD_CSP]
          }
        })
      })
    }

    language = loadLanguage()
    registerIpc()
    startBackend()
    mainWindow = createWindow()
  })
}
