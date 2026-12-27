import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process'
import {
  MAX_LOGS,
  MAX_STDERR_LINES,
  type BackendCrash,
  type BackendEvent,
  type BackendSnapshot,
  type ClientCommand,
  type RendererCommand,
  type StreamEvent
} from '@shared/protocol'
import type { Strings } from '@shared/strings'
import { parseBackendEvent, validateClientCommand } from '@shared/validation'
import type { BackendLaunchSpec } from './paths'

export interface BackendCallbacks {
  onEvent: (seq: number, event: StreamEvent) => void
  onInstallingUpdate: () => void
}

export interface SequencedSnapshot {
  seq: number
  snapshot: BackendSnapshot
}

export class BackendProcess {
  private child: ChildProcessWithoutNullStreams | null = null
  private stdoutPartial = ''
  private stderrPartial = ''
  private stderrLines: string[] = []
  private shutdownRequested = false
  private shutdownPromise: Promise<void> | null = null
  private exited = false
  private seq = 0

  private snapshot: BackendSnapshot = {
    hello: null,
    checks: null,
    run: null,
    progress: [],
    update: null,
    logs: [],
    crashed: null
  }

  constructor(
    private readonly spec: BackendLaunchSpec,
    private readonly callbacks: BackendCallbacks,
    private readonly strings: Strings
  ) {}

  start(): void {
    const child = spawn(this.spec.command, this.spec.args, {
      cwd: this.spec.cwd,
      env: this.spec.env,
      stdio: ['pipe', 'pipe', 'pipe'],
      windowsHide: true
    })
    this.child = child

    child.stdout.setEncoding('utf8')
    child.stderr.setEncoding('utf8')

    child.stdout.on('data', (chunk: string) => {
      this.handleStdoutChunk(chunk)
    })

    child.stderr.on('data', (chunk: string) => {
      this.handleStderrChunk(chunk)
    })

    child.on('error', (err) => {
      this.pushStderrLine(this.strings.backendStartFailed(err.message))
      this.handleTermination(null, null)
    })

    child.on('close', (code, signal) => {
      this.flushPartials()
      this.handleTermination(code, signal)
    })
  }

  getSequencedSnapshot(): SequencedSnapshot {
    return {
      seq: this.seq,
      snapshot: this.getSnapshot()
    }
  }

  getSnapshot(): BackendSnapshot {
    return {
      hello: this.snapshot.hello,
      checks: this.snapshot.checks,
      run: this.snapshot.run,
      progress: this.snapshot.progress.map((item) => ({ ...item })),
      update: this.snapshot.update,
      logs: [...this.snapshot.logs],
      crashed: this.snapshot.crashed
        ? {
            ...this.snapshot.crashed,
            stderrTail: [...this.snapshot.crashed.stderrTail]
          }
        : null
    }
  }

  getLogDir(): string | null {
    return this.snapshot.hello?.logDir ?? null
  }

  isBusy(): boolean {
    const state = this.snapshot.run?.state
    return state === 'armed' || state === 'running'
  }

  hasExited(): boolean {
    return this.exited
  }

  sendRendererCommand(input: unknown): void {
    const command: RendererCommand = validateClientCommand(input, this.snapshot.hello?.games)
    this.writeCommand(command)
  }

  shutdown(timeoutMs = 3000): Promise<void> {
    if (this.exited || !this.child) {
      this.exited = true
      return Promise.resolve()
    }
    if (this.shutdownPromise) {
      return this.shutdownPromise
    }

    this.shutdownRequested = true
    const child = this.child

    this.shutdownPromise = new Promise<void>((resolve) => {
      let settled = false
      const finish = (): void => {
        if (settled) return
        settled = true
        clearTimeout(timer)
        resolve()
      }

      const timer = setTimeout(() => {
        if (!this.exited) {
          child.kill()
        }
        finish()
      }, timeoutMs)

      child.once('close', finish)

      if (child.stdin.writable) {
        child.stdin.write(`${JSON.stringify({ type: 'shutdown' } satisfies ClientCommand)}\n`)
        child.stdin.end()
      } else {
        child.kill()
      }
    })

    return this.shutdownPromise
  }

  private writeCommand(command: ClientCommand): void {
    if (this.exited || !this.child || !this.child.stdin.writable) {
      throw new Error(this.strings.backendUnavailable)
    }
    this.child.stdin.write(`${JSON.stringify(command)}\n`)
  }

  private handleStdoutChunk(chunk: string): void {
    this.stdoutPartial += chunk
    const lines = this.stdoutPartial.split('\n')
    this.stdoutPartial = lines.pop() ?? ''

    for (const rawLine of lines) {
      const line = rawLine.replace(/\r$/, '')
      if (line.length === 0) continue
      this.handleStdoutLine(line)
    }
  }

  private handleStdoutLine(line: string): void {
    let event: BackendEvent
    try {
      event = parseBackendEvent(line)
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err)
      this.pushStderrLine(msg)
      this.pushStderrLine(`Raw line: ${line}`)
      if (this.child && !this.exited) {
        this.child.kill()
      }
      return
    }

    this.applyEventToSnapshot(event)
    this.seq += 1
    this.callbacks.onEvent(this.seq, event)

    if (event.type === 'update' && event.state === 'installing') {
      this.callbacks.onInstallingUpdate()
    }
  }

  private applyEventToSnapshot(event: BackendEvent): void {
    switch (event.type) {
      case 'hello':
        this.snapshot.hello = event
        break
      case 'checks':
        this.snapshot.checks = event
        break
      case 'run':
        this.snapshot.run = event
        break
      case 'progress_reset':
        this.snapshot.progress = []
        break
      case 'progress': {
        const existing = this.snapshot.progress.find((p) => p.label === event.label)
        if (existing) {
          existing.done = event.done
          existing.total = event.total
        } else {
          this.snapshot.progress.push({
            label: event.label,
            done: event.done,
            total: event.total
          })
        }
        break
      }
      case 'log':
        this.snapshot.logs.push(event)
        if (this.snapshot.logs.length > MAX_LOGS) {
          this.snapshot.logs = this.snapshot.logs.slice(-MAX_LOGS)
        }
        break
      case 'update':
        this.snapshot.update = event
        break
    }
  }

  private handleStderrChunk(chunk: string): void {
    this.stderrPartial += chunk
    const lines = this.stderrPartial.split('\n')
    this.stderrPartial = lines.pop() ?? ''

    for (const rawLine of lines) {
      this.pushStderrLine(rawLine.replace(/\r$/, ''))
    }
  }

  private flushPartials(): void {
    if (this.stdoutPartial.length > 0) {
      const rest = this.stdoutPartial.replace(/\r$/, '')
      this.stdoutPartial = ''
      if (rest.length > 0) {
        this.handleStdoutLine(rest)
      }
    }
    if (this.stderrPartial.length > 0) {
      const rest = this.stderrPartial.replace(/\r$/, '')
      this.stderrPartial = ''
      if (rest.length > 0) {
        this.pushStderrLine(rest)
      }
    }
  }

  private pushStderrLine(line: string): void {
    this.stderrLines.push(line)
    if (this.stderrLines.length > MAX_STDERR_LINES) {
      this.stderrLines = this.stderrLines.slice(-MAX_STDERR_LINES)
    }
  }

  private handleTermination(code: number | null, signal: NodeJS.Signals | null): void {
    if (this.exited) return
    this.exited = true

    if (this.shutdownRequested) return

    const crash: BackendCrash = {
      exitCode: code,
      signal: signal ?? null,
      stderrTail: [...this.stderrLines]
    }
    this.snapshot.crashed = crash
    this.seq += 1
    this.callbacks.onEvent(this.seq, { type: 'backend_crashed', crash })
  }
}
