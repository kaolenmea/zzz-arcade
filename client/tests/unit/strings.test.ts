import { describe, expect, it } from 'vitest'
import { languageForLocale } from '@shared/strings'

describe('languageForLocale', () => {
  it.each([
    ['zh-CN', 'zh'],
    ['zh-Hant-TW', 'zh'],
    ['ja', 'ja'],
    ['ko-KR', 'ko'],
    ['en-GB', 'en'],
    ['fr-FR', 'en']
  ])('maps %s to %s', (locale, language) => {
    expect(languageForLocale(locale)).toBe(language)
  })
})
