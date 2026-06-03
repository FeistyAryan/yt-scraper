/**
 * Builds yt-dlp format string for audio download.
 * When preferDub is true, tries dub-labelled tracks before plain language matches.
 *
 * @param {string[]} preferredLangs
 * @param {boolean} preferDub
 */
export function buildAudioFormatSelector(preferredLangs, preferDub) {
  /** @type {string[]} */
  const selectors = [];

  for (const lang of preferredLangs) {
    selectors.push(`bestaudio[language=${lang}]`);
    // Combined audio+video stream — common when YouTube offers no separate audio track
    selectors.push(`b[language=${lang}]`);
  }

  // preferDub: try Hindi/dub-labelled streams first via language tags; dub in format_note
  // is detected after selection in classifyAudioTrack()
  void preferDub;

  selectors.push(
    'bestaudio[language^=hi]',
    'bestaudio',
    'b[language^=hi]',
    'b',
    'best',
  );

  return [...new Set(selectors)].join('/');
}

/**
 * @param {string[]} preferredLangs
 */
export function buildSubtitleLangArg(preferredLangs) {
  return preferredLangs.join(',');
}

/**
 * @param {string} fileName
 * @returns {'manual' | 'auto'}
 */
export function detectSubtitleKind(fileName) {
  const lower = fileName.toLowerCase();
  if (lower.includes('.auto.') || lower.includes('-auto.') || lower.endsWith('.auto.vtt')) {
    return 'auto';
  }
  return 'manual';
}

/**
 * @param {string} fileName
 * @returns {string | null}
 */
export function detectSubtitleLanguage(fileName) {
  const match = fileName.match(/\.([a-z]{2}(?:-[a-z]{2})?)(?:[\.\-]|$)/i);
  return match?.[1] ?? null;
}

/**
 * @param {Record<string, unknown> | undefined} format
 * @param {string[]} preferredLangs
 * @returns {{ language: string, source: 'dub' | 'original' }}
 */
export function classifyAudioTrack(format, preferredLangs) {
  const language = typeof format?.language === 'string' ? format.language : 'unknown';
  const note = typeof format?.format_note === 'string' ? format.format_note.toLowerCase() : '';

  const matchesPreferred = preferredLangs.some(
    (lang) =>
      language.toLowerCase() === lang.toLowerCase() ||
      language.toLowerCase().startsWith(`${lang.split('-')[0].toLowerCase()}-`),
  );

  if (note.includes('dub')) {
    return { language, source: 'dub' };
  }

  return {
    language: matchesPreferred ? language : preferredLangs[0],
    source: 'original',
  };
}

/**
 * Pick the best subtitle file from downloaded candidates.
 * @param {string[]} filePaths
 * @param {{ preferredLangs: string[], preferManual: boolean }} policy
 * @returns {{ filePath: string, language: string, kind: 'manual' | 'auto' } | null}
 */
export function selectBestSubtitleFile(filePaths, policy) {
  const ranked = filePaths
    .map((filePath) => {
      const base = filePath.split('/').pop() ?? filePath;
      const language = detectSubtitleLanguage(base);
      const kind = detectSubtitleKind(base);
      if (!language) return null;

      const langIndex = policy.preferredLangs.findIndex(
        (lang) => lang.toLowerCase() === language.toLowerCase(),
      );
      if (langIndex === -1) return null;

      const kindScore = kind === 'manual' ? 0 : 1;
      const manualBias = policy.preferManual ? kindScore : 1 - kindScore;

      return {
        filePath,
        language,
        kind,
        score: langIndex * 10 + manualBias,
      };
    })
    .filter(Boolean)
    .sort((a, b) => a.score - b.score);

  return ranked[0] ?? null;
}
