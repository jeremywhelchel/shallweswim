/** Exhaustiveness check for a `switch` over a discriminated union. */
export function assertNever(value: never): never {
  throw new Error(`Unhandled state: ${JSON.stringify(value)}`);
}
