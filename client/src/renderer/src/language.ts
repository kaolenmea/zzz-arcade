import { STRINGS, type Language } from '@shared/strings'

/** The main process puts the language in the page address; changing it reloads the page. */
export const language = new URLSearchParams(window.location.search).get('language') as Language
export const strings = STRINGS[language]
