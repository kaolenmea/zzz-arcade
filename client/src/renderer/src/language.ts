import { STRINGS, type Language } from '@shared/strings'

/** 主进程加载页面时在地址里带上语言；切换语言会重新加载页面。 */
export const language = new URLSearchParams(window.location.search).get('language') as Language
export const strings = STRINGS[language]
