import { describe, expect, it } from 'vitest'
import type { StreamEvent } from '@shared/protocol'
import { STRINGS } from '@shared/strings'
import { BackendProcess } from '../../src/main/backend'

function waitFor(predicate: () => boolean, timeoutMs = 5000): Promise<void> {
  return new Promise((resolve, reject) => {
    const start = Date.now()
    const timer = setInterval(() => {
      if (predicate()) {
        clearInterval(timer)
        resolve()
      } else if (Date.now() - start > timeoutMs) {
        clearInterval(timer)
        reject(new Error('waitFor timeout'))
      }
    }, 15)
  })
}

describe('BackendProcess', () => {
  it('parses JSONL events, maintains snapshot, forwards commands, and shuts down cleanly', async () => {
    const script = `
      const readline = require('node:readline');
      const emit = (o) => process.stdout.write(JSON.stringify(o) + '\\n');
      emit({
        type: 'hello', protocol: 1, version: '0.2.0', logDir: '/tmp/test-logs',
        games: [{ id: 'mach25', name: '25 马赫', subtitle: 'sub', description: 'd', supportedPages: 'p', defaultRounds: 80, minRounds: 1, maxRounds: 200 }]
      });
      emit({
        type: 'checks',
        admin: { state: 'ok', text: 'ok' },
        ocr: { state: 'ok', text: 'ok' },
        window: { state: 'ok', text: 'ok' }
      });
      emit({ type: 'run', state: 'idle', gameId: null, summary: '等待启动' });
      const rl = readline.createInterface({ input: process.stdin });
      rl.on('line', (line) => {
        const cmd = JSON.parse(line);
        if (cmd.type === 'start') {
          emit({ type: 'progress_reset' });
          emit({ type: 'progress', label: '成就', done: 1, total: 30 });
          emit({ type: 'run', state: 'armed', gameId: cmd.gameId, summary: 'rounds=' + cmd.rounds });
        } else if (cmd.type === 'shutdown') {
          process.exit(0);
        }
      });
    `

    const events: StreamEvent[] = []
    let installingCount = 0
    const backend = new BackendProcess(
      { command: process.execPath, args: ['-e', script], env: { ...process.env } },
      {
        onEvent: (_seq, ev) => events.push(ev),
        onInstallingUpdate: () => {
          installingCount += 1
        }
      },
      STRINGS.zh
    )

    backend.start()
    await waitFor(() => backend.getSnapshot().run?.state === 'idle')

    expect(backend.getLogDir()).toBe('/tmp/test-logs')
    expect(backend.isBusy()).toBe(false)

    backend.sendRendererCommand({ type: 'start', gameId: 'mach25', rounds: 45 })
    await waitFor(() => backend.getSnapshot().run?.state === 'armed')

    expect(backend.isBusy()).toBe(true)
    expect(backend.getSnapshot().run?.summary).toBe('rounds=45')
    expect(backend.getSnapshot().progress).toEqual([{ label: '成就', done: 1, total: 30 }])

    await backend.shutdown(2000)
    expect(backend.hasExited()).toBe(true)
    expect(backend.getSnapshot().crashed).toBeNull()
    expect(installingCount).toBe(0)
    expect(events.some((e) => e.type === 'backend_crashed')).toBe(false)
  })

  it('reports backend crash with exit code and capped stderr tail when exiting without shutdown', async () => {
    const script = `
      const fs = require('node:fs');
      for (let i = 1; i <= 250; i++) {
        fs.writeSync(2, 'err-line-' + i + '\\n');
      }
      process.exit(1);
    `

    const events: StreamEvent[] = []
    const backend = new BackendProcess(
      { command: process.execPath, args: ['-e', script], env: { ...process.env } },
      {
        onEvent: (_seq, ev) => events.push(ev),
        onInstallingUpdate: () => {}
      },
      STRINGS.zh
    )

    backend.start()
    await waitFor(() => backend.getSnapshot().crashed !== null)

    const crash = backend.getSnapshot().crashed!
    expect(crash.exitCode).toBe(1)
    expect(crash.stderrTail).toHaveLength(200)
    expect(crash.stderrTail[0]).toBe('err-line-51')
    expect(crash.stderrTail[199]).toBe('err-line-250')
    expect(events.some((e) => e.type === 'backend_crashed')).toBe(true)
  })

  it('triggers onInstallingUpdate callback on update installing event', async () => {
    const script = `
      process.stdout.write(JSON.stringify({
        type: 'update', state: 'installing', version: '0.3.0', canInstall: false, message: 'installing'
      }) + '\\n');
      process.stdin.resume();
      process.stdin.on('end', () => process.exit(0));
    `
    let installingTriggered = false
    const backend = new BackendProcess(
      { command: process.execPath, args: ['-e', script], env: { ...process.env } },
      {
        onEvent: () => {},
        onInstallingUpdate: () => {
          installingTriggered = true
        }
      },
      STRINGS.zh
    )

    backend.start()
    await waitFor(() => installingTriggered)
    await backend.shutdown(2000)
    expect(installingTriggered).toBe(true)
  })
})
