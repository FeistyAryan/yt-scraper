import { execa } from 'execa';
import { DependencyError } from '../../models/errors.js';

/**
 * @param {string} binary
 * @param {string[]} args
 * @param {{ cwd?: string }} [options]
 */
export async function runCommand(binary, args, options = {}) {
  try {
    return await execa(binary, args, {
      cwd: options.cwd,
      reject: true,
      all: true,
    });
  } catch (error) {
    if (/** @type {NodeJS.ErrnoException} */ (error).code === 'ENOENT') {
      throw new DependencyError(binary, /** @type {Error} */ (error));
    }
    throw error;
  }
}

/**
 * @param {string} binary
 */
export async function assertBinaryExists(binary) {
  try {
    await execa(binary, ['--version'], { reject: true });
  } catch (error) {
    if (/** @type {NodeJS.ErrnoException} */ (error).code === 'ENOENT') {
      throw new DependencyError(binary, /** @type {Error} */ (error));
    }
    // ffmpeg returns non-zero for --version on some builds; ENOENT is the critical case.
  }
}
