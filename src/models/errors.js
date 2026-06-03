export class ScraperError extends Error {
  /** @param {string} message @param {Record<string, unknown>} [context] */
  constructor(message, context = {}) {
    super(message);
    this.name = 'ScraperError';
    this.context = context;
  }
}

export class DependencyError extends ScraperError {
  /** @param {string} binary @param {Error} [cause] */
  constructor(binary, cause) {
    super(`${binary} is required but was not found or failed`, { binary });
    this.name = 'DependencyError';
    this.cause = cause;
  }
}

export class DownloadError extends ScraperError {
  /** @param {string} message @param {Record<string, unknown>} [context] */
  constructor(message, context) {
    super(message, context);
    this.name = 'DownloadError';
  }
}
