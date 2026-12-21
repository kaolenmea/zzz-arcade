import path from 'node:path'
import { app, BrowserWindow, dialog, ipcMain, Menu, session, shell } from 'electron'
import type { StreamEvent } from '@shared/protocol'
import { BackendProcess } from './backend'
import { resolveBackendLaunchSpec } from './paths'

const PROD_CSP =
  "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; font-src 'self'; connect-src 'none'; base-uri 'none'; form-action 'none'"

let mainWindow: BrowserWindow | null = null
let backend: BackendProcess | null = null
let allowCloseWithoutPrompt = false
let backendShutdownDone = false

function sendEventToRenderer(seq: number, event: StreamEvent): void {
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.webContents.send('arcade:event', seq, event)
  }
}

function createWindow(): BrowserWindow {
  const isDev = Boolean(process.env.ELECTRON_RENDERER_URL)

  const win = new BrowserWindow({
    width: 1000,
    height: 680,
    minWidth: 860,
    minHeight: 600,
    title: '绝区零电玩店',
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
    void dialog
      .showMessageBox(win, {
        type: 'warning',
        title: '绝区零电玩店',
        message: '自动化正在运行，关闭会立即停止。',
        buttons: ['继续关闭', '取消'],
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

  if (isDev && process.env.ELECTRON_RENDERER_URL) {
    void win.loadURL(process.env.ELECTRON_RENDERER_URL)
  } else {
    void win.loadFile(path.join(__dirname, '../renderer/index.html'))
  }

  return win
}

function registerIpc(): void {
  ipcMain.handle('arcade:get-snapshot', () => {
    if (!backend) {
      throw new Error('后台服务尚未初始化')
    }
    return backend.getSequencedSnapshot()
  })

  ipcMain.handle('arcade:send', (_event, command: unknown) => {
    if (!backend) {
      throw new Error('后台服务尚未初始化')
    }
    backend.sendRendererCommand(command)
  })

  ipcMain.handle('arcade:open-log-dir', async () => {
    const logDir = backend?.getLogDir()
    if (!logDir) {
      throw new Error('日志目录尚未就绪')
    }
    const err = await shell.openPath(logDir)
    if (err) {
      throw new Error(`无法打开日志目录：${err}`)
    }
  })

  ipcMain.handle('arcade:relaunch', () => {
    allowCloseWithoutPrompt = true
    app.relaunch()
    app.exit(0)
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

    registerIpc()

    const spec = resolveBackendLaunchSpec({
      isPackaged: app.isPackaged,
      resourcesPath: process.resourcesPath,
      appPath: app.getAppPath(),
      pid: process.pid,
      platform: process.platform,
      env: process.env
    })

    backend = new BackendProcess(spec, {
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
    })
    backend.start()

    mainWindow = createWindow()
  })
}
