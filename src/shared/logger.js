import pino from 'pino';

/** @param {{ pretty?: boolean }} [options] */
export function createLogger(options = {}) {
  const pretty = options.pretty ?? process.env.NODE_ENV !== 'production';

  return pino({
    level: process.env.LOG_LEVEL ?? 'info',
    transport: pretty
      ? {
          target: 'pino-pretty',
          options: {
            colorize: true,
            translateTime: 'SYS:standard',
            ignore: 'pid,hostname',
          },
        }
      : undefined,
  });
}
