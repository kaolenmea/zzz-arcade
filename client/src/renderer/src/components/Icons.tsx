import type { ReactElement } from 'react'

export function BrandMark(): ReactElement {
  return (
    <svg className="brand-mark" viewBox="0 0 32 32" width="28" height="28" aria-hidden="true">
      <rect x="1" y="1" width="30" height="30" rx="8" fill="#18181B" />
      <rect x="6" y="6" width="20" height="20" rx="4" fill="#27272A" />
      <circle cx="22" cy="9.5" r="1.5" fill="#2563EB" />
      <rect x="11.5" y="11" width="9" height="11" rx="4.5" fill="none" stroke="#FFFFFF" strokeWidth="2.2" />
      <rect x="15" y="14.5" width="2" height="4" rx="1" fill="#2563EB" />
    </svg>
  )
}

export function CheckCircleIcon(): ReactElement {
  return (
    <svg className="icon icon-ok" viewBox="0 0 16 16" width="16" height="16" aria-hidden="true">
      <circle cx="8" cy="8" r="6.5" fill="none" stroke="currentColor" strokeWidth="1.6" />
      <path
        d="M5.2 8.2L7.1 10.1L10.9 6.1"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  )
}

export function ErrorCircleIcon(): ReactElement {
  return (
    <svg className="icon icon-fail" viewBox="0 0 16 16" width="16" height="16" aria-hidden="true">
      <circle cx="8" cy="8" r="6.5" fill="none" stroke="currentColor" strokeWidth="1.6" />
      <path
        d="M5.7 5.7L10.3 10.3M10.3 5.7L5.7 10.3"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
      />
    </svg>
  )
}

export function InfoCircleIcon(): ReactElement {
  return (
    <svg className="icon" viewBox="0 0 16 16" width="16" height="16" aria-hidden="true">
      <circle cx="8" cy="8" r="6.5" fill="none" stroke="currentColor" strokeWidth="1.6" />
      <path d="M8 7.3V11" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
      <circle cx="8" cy="5.1" r="0.9" fill="currentColor" />
    </svg>
  )
}

export function SpinnerIcon({ size = 16 }: { size?: number }): ReactElement {
  return (
    <svg
      className="icon icon-spinner"
      viewBox="0 0 16 16"
      width={size}
      height={size}
      aria-hidden="true"
    >
      <circle
        cx="8"
        cy="8"
        r="6"
        fill="none"
        stroke="currentColor"
        strokeOpacity="0.22"
        strokeWidth="2"
      />
      <circle
        className="spinner-arc"
        cx="8"
        cy="8"
        r="6"
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeDasharray="16 22"
      />
    </svg>
  )
}

export function FolderIcon(): ReactElement {
  return (
    <svg className="icon" viewBox="0 0 16 16" width="15" height="15" aria-hidden="true">
      <path
        d="M2.2 4.5C2.2 3.8 2.8 3.2 3.5 3.2H6.4L7.7 4.7H12.5C13.2 4.7 13.8 5.3 13.8 6V11.5C13.8 12.2 13.2 12.8 12.5 12.8H3.5C2.8 12.8 2.2 12.2 2.2 11.5V4.5Z"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.4"
        strokeLinejoin="round"
      />
    </svg>
  )
}

export function ChevronIcon({ expanded }: { expanded: boolean }): ReactElement {
  return (
    <svg className="icon" viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">
      {expanded ? (
        <path
          d="M4.2 6.2L8 10L11.8 6.2"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.6"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      ) : (
        <path
          d="M6.2 4.2L10 8L6.2 11.8"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.6"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      )}
    </svg>
  )
}

export function PlayIcon(): ReactElement {
  return (
    <svg className="icon" viewBox="0 0 16 16" width="16" height="16" aria-hidden="true">
      <path d="M4.5 3.2L12.6 8L4.5 12.8V3.2Z" fill="currentColor" />
    </svg>
  )
}

export function StopIcon(): ReactElement {
  return (
    <svg className="icon" viewBox="0 0 16 16" width="15" height="15" aria-hidden="true">
      <rect x="3.5" y="3.5" width="9" height="9" rx="1.6" fill="currentColor" />
    </svg>
  )
}

export function AlertTriangleIcon(): ReactElement {
  return (
    <svg className="icon" viewBox="0 0 24 24" width="24" height="24" aria-hidden="true">
      <path
        d="M12 3.5L21 19.5H3L12 3.5Z"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinejoin="round"
      />
      <path d="M12 9.5V14" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
      <circle cx="12" cy="16.8" r="1" fill="currentColor" />
    </svg>
  )
}
