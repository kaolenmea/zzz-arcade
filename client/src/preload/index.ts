import { contextBridge, ipcRenderer } from 'electron'
import type { ArcadeBridge, BackendSnapshot, RendererCommand, StreamEvent } from '@shared/protocol'
import type { Language } from '@shared/strings'

interface SequencedSnapshot {
  seq: number
  snapshot: BackendSnapshot
}

type EventListener = (event: StreamEvent) => void

const listeners = new Set<EventListener>()
let syncedSeq: number | null = null
let pendingEvents: Array<{ seq: number; event: StreamEvent }> = []
let flushScheduled = false

function deliverEvent(seq: number, event: StreamEvent): void {
  if (syncedSeq === null || flushScheduled) {
    pendingEvents.push({ seq, event })
    if (pendingEvents.length > 4000) {
      pendingEvents = pendingEvents.slice(-4000)
    }
    return
  }
  if (seq <= syncedSeq) {
    return
  }
  syncedSeq = seq
  for (const listener of listeners) {
    listener(event)
  }
}

function flushPendingEvents(): void {
  flushScheduled = false
  if (syncedSeq === null) return
  const queue = pendingEvents
  pendingEvents = []
  for (const item of queue) {
    if (item.seq > syncedSeq) {
      syncedSeq = item.seq
      for (const listener of listeners) {
        listener(item.event)
      }
    }
  }
}

ipcRenderer.on('arcade:event', (_ipcEvent, seq: number, event: StreamEvent) => {
  deliverEvent(seq, event)
})

const api: ArcadeBridge = {
  getSnapshot: async (): Promise<BackendSnapshot> => {
    const res = (await ipcRenderer.invoke('arcade:get-snapshot')) as SequencedSnapshot
    syncedSeq = res.seq
    if (!flushScheduled && pendingEvents.length > 0) {
      flushScheduled = true
      setTimeout(flushPendingEvents, 0)
    }
    return res.snapshot
  },
  onEvent: (listener: EventListener): (() => void) => {
    listeners.add(listener)
    return () => {
      listeners.delete(listener)
    }
  },
  send: (command: RendererCommand): Promise<void> => ipcRenderer.invoke('arcade:send', command),
  openLogDir: (): Promise<void> => ipcRenderer.invoke('arcade:open-log-dir'),
  relaunch: (): Promise<void> => ipcRenderer.invoke('arcade:relaunch'),
  setLanguage: (language: Language): Promise<void> =>
    ipcRenderer.invoke('arcade:set-language', language)
}

contextBridge.exposeInMainWorld('arcade', api)
