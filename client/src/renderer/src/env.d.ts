/// <reference types="vite/client" />
import type { ArcadeBridge } from '@shared/protocol'

declare global {
  interface Window {
    arcade: ArcadeBridge
  }
}
